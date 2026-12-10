"""End-to-end 5-month backtest driving the ACTUAL McxGoldmSpreadDesk on Kite API data.

Fetches real continuous MCX GOLDM daily bars from Kite Connect API
(``kite.historical_data(..., 'day', continuous=True)``), synthesizes realistic
GOLDM option quotes (Black-76 + 20-day rolling realized volatility + observed
~0.35% live bid/ask spread depth), and replays every trading session directly
through ``McxGoldmSpreadDesk.step(...)``, ``McxSpreadExecutor``, and
``OrderManager('PAPER', product='NRML')`` with temporary JSON state persistence.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, time, timedelta
import logging
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from kite import get_kite_client
from scripts.backtest_mcx_vol_regime import ceil_to_tick, floor_to_tick
from strategy.holidays import NSE_FIXED_HOLIDAYS
from strategy.mcx_spreads.desk import McxGoldmSpreadDesk
from strategy.mcx_spreads.models import McxSpreadConfig
from strategy.mcx_spreads.specs import get_mcx_spread_spec
from strategy.options_model import black_76_price, compute_fractional_dte
from strategy.order_manager import OrderManager

logger = logging.getLogger("backtest.goldm_desk_kite")
_KITE_DAILY_CACHE = ROOT_DIR / "data" / "kite_goldm_continuous_daily.parquet"


def fetch_kite_goldm_daily(
    lookback_days: int = 240,
    force_fetch: bool = False,
    cache_path: Path = _KITE_DAILY_CACHE,
) -> pd.DataFrame:
    """Fetch continuous MCX GOLDM daily OHLCV bars from Kite Connect API."""
    if not force_fetch and cache_path.exists():
        df = pd.read_parquet(cache_path)
        if not df.empty:
            logger.info("Loaded cached Kite GOLDM daily bars from %s (%d rows)", cache_path, len(df))
            return df

    kite = get_kite_client(config=None, check_market_hours=False, ignore_holidays=True)
    mcx_inst = kite.instruments("MCX")
    futs = sorted(
        (
            r
            for r in mcx_inst
            if str(r.get("name", "")).upper() == "GOLDM" and str(r.get("instrument_type", "")).upper() == "FUT"
        ),
        key=lambda r: pd.Timestamp(r["expiry"]).date(),
    )
    if not futs:
        raise RuntimeError("No active GOLDM FUT found in Kite MCX instruments")

    fut_token = int(futs[0]["instrument_token"])
    end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=lookback_days)
    logger.info("Fetching %d days of continuous GOLDM daily bars from Kite (token=%d)...", lookback_days, fut_token)
    records = kite.historical_data(fut_token, start_dt, end_dt, "day", continuous=True)
    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError("Kite returned empty continuous GOLDM daily history")

    df["trade_date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.date
    df = df.sort_values("trade_date").drop_duplicates(subset=["trade_date"]).reset_index(drop=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    return df


class KiteHistoricalSpreadFeed:
    """Implements McxQuoteFeed over real Kite daily OHLCV bars + modeled option chains."""

    def __init__(self, daily_df: pd.DataFrame, spread_pct: float = 0.0035) -> None:
        self.daily_df = daily_df.copy().sort_values("trade_date").reset_index(drop=True)
        closes = self.daily_df["close"].astype(float)
        hv = (np.log(closes / closes.shift(1)).rolling(20, min_periods=5).std() * np.sqrt(252.0)).clip(0.12, 0.70).fillna(0.16)
        self.daily_df["hv20"] = hv
        self.spread_pct = spread_pct
        self.spec = get_mcx_spread_spec("GOLDM")
        self.current_dt: datetime = datetime.now()
        self.current_spot: float = float(closes.iloc[-1])
        self.current_iv: float = float(hv.iloc[-1])
        self._inst_cache: Dict[date, List[Dict[str, Any]]] = {}

    def set_cursor(self, cur_dt: datetime, spot: float, iv: float) -> None:
        self.current_dt = cur_dt
        self.current_spot = float(spot)
        self.current_iv = float(iv)

    @staticmethod
    def _month_opt_expiry(year: int, month: int) -> date:
        cand = date(year, month, 29 if month != 2 else 28)
        while cand.weekday() >= 5 or (cand.month, cand.day) in NSE_FIXED_HOLIDAYS:
            cand -= timedelta(days=1)
        return cand

    @classmethod
    def _active_opt_expiry(cls, cur_date: date) -> date:
        exp = cls._month_opt_expiry(cur_date.year, cur_date.month)
        if cur_date > exp:
            nm = cur_date.month + 1 if cur_date.month < 12 else 1
            ny = cur_date.year if cur_date.month < 12 else cur_date.year + 1
            exp = cls._month_opt_expiry(ny, nm)
        return exp

    def _build_month_instruments(self, cur_date: date) -> List[Dict[str, Any]]:
        if cur_date in self._inst_cache:
            return self._inst_cache[cur_date]

        opt_exp = self._active_opt_expiry(cur_date)
        next_m = opt_exp.month + 1 if opt_exp.month < 12 else 1
        next_y = opt_exp.year if opt_exp.month < 12 else opt_exp.year + 1
        fut_exp = date(next_y, next_m, 5)
        ym = opt_exp.strftime("%y%b").upper()
        fut_ym = fut_exp.strftime("%y%b").upper()

        rows: List[Dict[str, Any]] = [
            {
                "name": "GOLDM",
                "instrument_type": "FUT",
                "expiry": fut_exp,
                "tradingsymbol": f"GOLDM{fut_ym}FUT",
                "strike": 0.0,
                "instrument_token": 999001,
            }
        ]
        # Build strike ladder covering wide historical spot range (100k..180k in 500 steps)
        for strike in range(100000, 185000, int(self.spec.strike_step)):
            for opt_type in ("CE", "PE"):
                rows.append(
                    {
                        "name": "GOLDM",
                        "instrument_type": opt_type,
                        "expiry": opt_exp,
                        "tradingsymbol": f"GOLDM{ym}{strike}{opt_type}",
                        "strike": float(strike),
                        "instrument_token": 1000000 + strike + (1 if opt_type == "CE" else 2),
                    }
                )
        self._inst_cache[cur_date] = rows
        return rows

    def instruments(self, exchange: Optional[str] = None) -> List[Dict[str, Any]]:
        return self._build_month_instruments(self.current_dt.date())

    def historical_data(self, token: Any, from_dt: Any, to_dt: Any, interval: str) -> List[Dict[str, Any]]:
        cur_d = self.current_dt.date()
        sub = self.daily_df[self.daily_df["trade_date"] < cur_d]
        return [{"date": r.trade_date, "close": float(r.close)} for r in sub.itertuples(index=False)]

    def ltp(self, *instruments: Any) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for sym in instruments:
            out[str(sym)] = {"last_price": self.current_spot}
        return out

    def _quote_for_symbol(self, sym: str) -> Dict[str, Any]:
        bare = sym.split(":", 1)[-1]
        if bare.endswith("FUT"):
            half = max(1.0, round(self.current_spot * 0.0001))
            return {
                "last_price": self.current_spot,
                "oi": 5000,
                "depth": {"buy": [{"price": self.current_spot - half}], "sell": [{"price": self.current_spot + half}]},
            }

        opt_type = bare[-2:]
        strike = float(bare[10:-2])
        ym_dt = datetime.strptime(bare[5:10], "%y%b")
        opt_exp = self._month_opt_expiry(ym_dt.year, ym_dt.month)
        dte = compute_fractional_dte(opt_exp, self.current_dt)
        mid = max(self.spec.tick_size, black_76_price(self.current_spot, strike, dte, self.current_iv, 0.065, opt_type))
        spread = max(2.0 * self.spec.tick_size, round((mid * self.spread_pct) / self.spec.tick_size) * self.spec.tick_size)
        bid = max(self.spec.tick_size, floor_to_tick(mid - 0.5 * spread, self.spec.tick_size))
        ask = ceil_to_tick(bid + spread, self.spec.tick_size)
        return {
            "last_price": 0.5 * (bid + ask),
            "oi": 2000,
            "depth": {"buy": [{"price": bid}], "sell": [{"price": ask}]},
        }

    def quote(self, instruments: Any) -> Dict[str, Any]:
        syms = [instruments] if isinstance(instruments, str) else list(instruments)
        return {str(s): self._quote_for_symbol(str(s)) for s in syms}


def run_actual_desk_backtest(
    daily_df: pd.DataFrame,
    months: int = 5,
    lots: int = 2,
    intrabar_stress: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Replay Kite daily bars directly through McxGoldmSpreadDesk over trailing N months."""
    df = daily_df.copy()
    if "trade_date" not in df.columns:
        df["trade_date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.date
    df = df.sort_values("trade_date").reset_index(drop=True)

    max_d = pd.Timestamp(df["trade_date"].max())
    cutoff_d = ((max_d.normalize() + pd.Timedelta(days=1)) - pd.DateOffset(months=months)).date() if months > 0 else df["trade_date"].min()

    feed = KiteHistoricalSpreadFeed(df)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        cfg = McxSpreadConfig(
            symbol="GOLDM",
            lots=lots,
            mode="PAPER",
            product="NRML",
            ignore_holidays=True,
            state_file=str(tmp_path / "backtest_state.json"),
        )
        om = OrderManager(mode="PAPER", product="NRML")
        desk = McxGoldmSpreadDesk(
            kite=feed,
            order_manager=om,
            config=cfg,
            ledger_path=tmp_path / "backtest_ledger.csv",
        )

        for row in feed.daily_df.itertuples(index=False):
            t_date: date = row.trade_date
            if t_date < cutoff_d:
                continue
            iv = float(row.hv20)

            # Optional conservative intrabar adverse excursion monitor when a spread is open
            if intrabar_stress and desk.state.status == "OPEN":
                adv_spot = float(row.low) if desk.state.opt_type == "PE" else float(row.high)
                feed.set_cursor(datetime.combine(t_date, time(14, 0)), adv_spot, iv)
                desk.step(now_ist=datetime.combine(t_date, time(14, 0)))

            # Normal 18:05 IST daily evaluation (entry, TP_50, SL_100, EXPIRY_T_MINUS_1)
            cur_dt = datetime.combine(t_date, time(18, 5))
            feed.set_cursor(cur_dt, float(row.close), iv)
            desk.step(now_ist=cur_dt)

        tdf = pd.DataFrame(desk.state.closed_trades)

    if tdf.empty:
        return tdf, {"trades": 0, "win_rate_pct": 0.0, "gross_pnl": 0.0, "costs": 0.0, "net_pnl": 0.0, "pf": 0.0, "max_dd": 0.0}

    net = tdf["net_pnl"].astype(float)
    wins = int((net > 0).sum())
    gw = float(net[net > 0].sum())
    gl = abs(float(net[net < 0].sum()))
    eq = net.cumsum()
    dd = float((eq - eq.cummax()).min())
    return tdf, {
        "start_date": str(cutoff_d),
        "end_date": str(df["trade_date"].max()),
        "trades": len(tdf),
        "win_rate_pct": round(100.0 * wins / len(tdf), 2),
        "gross_pnl": round(float(tdf["gross_pnl"].sum()), 2),
        "costs": round(float(tdf["total_costs"].sum()), 2),
        "net_pnl": round(float(net.sum()), 2),
        "pf": round(gw / gl, 2) if gl > 0 else float("inf"),
        "max_dd": round(dd, 2),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Backtest actual McxGoldmSpreadDesk on Kite GOLDM data")
    parser.add_argument("--months", type=int, default=5)
    parser.add_argument("--lots", type=int, default=2)
    parser.add_argument("--force-fetch", action="store_true")
    parser.add_argument("--intrabar-stress", action="store_true")
    parser.add_argument("--out-csv", type=Path, default=ROOT_DIR / "data" / "backtest_kite_goldm_desk_5m.csv")
    args = parser.parse_args(argv)

    df = fetch_kite_goldm_daily(lookback_days=260, force_fetch=args.force_fetch)
    tdf, summary = run_actual_desk_backtest(df, months=args.months, lots=args.lots, intrabar_stress=args.intrabar_stress)

    label = "INTRABAR_STRESS" if args.intrabar_stress else "EOD_1805"
    print(f"\n=== Actual McxGoldmSpreadDesk Backtest on Kite Continuous GOLDM ({args.months}M, {args.lots} lots, {label}) ===")
    print(summary)
    if not tdf.empty:
        print("\n--- Closed Trades ---")
        print(tdf[["date", "direction", "short_tsym", "long_tsym", "entry_credit", "exit_spread", "gross_pnl", "total_costs", "net_pnl", "exit_reason"]].to_string(index=False))
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        tdf.to_csv(args.out_csv, index=False)
        print(f"\nSaved trade log to {args.out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
