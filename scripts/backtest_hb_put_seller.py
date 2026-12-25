"""1-Year Black-76 Backtest of `hb-put-seller-desk` on the Top-50 High-Beta F&O Universe."""
from __future__ import annotations

import argparse
import calendar
import json
import logging
import math
import os
import sys
import time as time_mod
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from kite import get_kite_client
from strategy.costs import calculate_trade_costs
from strategy.event_calendar import event_day_name
from strategy.hb_stock_seller.models import HbStockSellerConfig as HbPutSellerConfig
from strategy.hb_stock_seller.sectors import KNOWN_FNO_SECTORS
from strategy.hb_stock_seller.signals import INDIA_VIX_TOKEN
from strategy.holidays import is_nse_holiday
from strategy.indicators import NIFTY_INDEX_TOKEN, compute_rsi14
from strategy.options_model import black_76_price

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError, ValueError):
        pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("backtest.hb_put_seller")


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _last_tuesday_expiry(year: int, month: int) -> date:
    last_day = calendar.monthrange(year, month)[1]
    d = date(year, month, last_day)
    while d.weekday() != 1:  # 1 = Tuesday
        d -= timedelta(days=1)
    while is_nse_holiday(d) or d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def _select_monthly_expiry(today: date, min_entry_dte: int) -> Tuple[date, int]:
    y, m = today.year, today.month
    for _ in range(4):
        exp = _last_tuesday_expiry(y, m)
        if exp >= today:
            dte = int(np.busday_count(today, exp))
            if dte >= min_entry_dte:
                return exp, dte
        m += 1
        if m > 12:
            m = 1
            y += 1
    raise RuntimeError(f"Could not find expiry >= {min_entry_dte} DTE from {today}")


def _fetch_hb_data(
    universe_stocks: Sequence[Dict[str, Any]],
    data_dir: Path,
    lookback_days: int = 730,
    force_fetch: bool = False,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    cache_path = data_dir / "hb50_kite_daily.parquet"
    vix_path = data_dir / "hb_indiavix_daily.parquet"
    nifty_path = data_dir / "turtle_nifty_daily.parquet"

    target_syms = {str(s["symbol"]).upper(): int(s["nse_token"]) for s in universe_stocks}
    need_fetch = force_fetch or not cache_path.exists() or not vix_path.exists()

    if not need_fetch:
        cdf = pd.read_parquet(cache_path)
        vdf = pd.read_parquet(vix_path)
        ndf = pd.read_parquet(nifty_path) if nifty_path.exists() else pd.DataFrame()
        if not cdf.empty and not vdf.empty and not ndf.empty and set(target_syms.keys()).issubset(set(cdf["symbol"].unique())):
            by_sym = {
                str(sym): grp.drop(columns=["symbol"]).reset_index(drop=True)
                for sym, grp in cdf.groupby("symbol")
                if sym in target_syms
            }
            return by_sym, ndf, vdf

    logger.info("Fetching %d days of daily OHLCV for %d HB50 symbols + VIX + NIFTY...", lookback_days, len(target_syms))
    kc = get_kite_client()
    end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=lookback_days)

    frames: List[pd.DataFrame] = []
    for idx, (sym, tok) in enumerate(sorted(target_syms.items()), 1):
        recs = kc.historical_data(tok, start_dt, end_dt, "day")
        if recs:
            sdf = pd.DataFrame(recs)
            sdf["symbol"] = sym
            frames.append(sdf)
        if idx % 20 == 0:
            logger.info("Fetched %d / %d HB50 symbols...", idx, len(target_syms))
        time_mod.sleep(0.35)

    cdf = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not cdf.empty:
        _atomic_write_parquet(cdf, cache_path)

    vix_recs = kc.historical_data(INDIA_VIX_TOKEN, start_dt, end_dt, "day")
    vdf = pd.DataFrame(vix_recs) if vix_recs else pd.DataFrame()
    if not vdf.empty:
        _atomic_write_parquet(vdf, vix_path)

    if nifty_path.exists():
        ndf = pd.read_parquet(nifty_path)
    else:
        n_recs = kc.historical_data(NIFTY_INDEX_TOKEN, start_dt, end_dt, "day")
        ndf = pd.DataFrame(n_recs) if n_recs else pd.DataFrame()
        if not ndf.empty:
            _atomic_write_parquet(ndf, nifty_path)

    by_sym = {
        str(sym): grp.drop(columns=["symbol"]).reset_index(drop=True)
        for sym, grp in cdf.groupby("symbol")
        if sym in target_syms
    }
    return by_sym, ndf, vdf


def _prepare_hb_symbol_table(raw_df: pd.DataFrame, cfg: HbPutSellerConfig) -> Dict[date, Dict[str, Any]]:
    """Precompute daily EMA20 H/L, EMA200, HV20, and strictly completed-week RSI(14) per date."""
    df = raw_df.copy()
    dts = pd.to_datetime(df["date"])
    if dts.dt.tz is not None:
        dts = dts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    df["d"] = dts.dt.normalize().astype("datetime64[ns]")
    df["trade_d"] = df["d"].dt.date
    df = df.sort_values("d").drop_duplicates(subset=["trade_d"]).reset_index(drop=True)
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)

    df["ema20_high"] = df["high"].ewm(span=cfg.ema_band_period, adjust=False).mean()
    df["ema20_low"] = df["low"].ewm(span=cfg.ema_band_period, adjust=False).mean()
    df["ema200"] = df["close"].ewm(span=cfg.ema_trend_period, adjust=False).mean()

    log_ret = np.log(df["close"] / df["close"].shift(1))
    df["hv20"] = log_ret.rolling(20, min_periods=10).std() * math.sqrt(252.0)

    # Strictly completed weekly bars mapped only to dates after the week ends (zero lookahead)
    w_df = (
        df.set_index("d")
        .resample("W-FRI")
        .agg(w_close=("close", "last"), last_d=("close", lambda s: s.index.max() if len(s) else pd.NaT))
        .dropna(subset=["w_close", "last_d"])
        .reset_index(drop=True)
    )
    w_df["w_rsi"] = compute_rsi14(w_df["w_close"], cfg.rsi_period)
    w_df["week_monday"] = w_df["last_d"].dt.to_period("W-SUN").apply(lambda p: p.start_time).astype("datetime64[ns]")
    w_df["available_from"] = (w_df["week_monday"] + pd.Timedelta(days=7)).astype("datetime64[ns]")

    merged = pd.merge_asof(
        df.sort_values("d"),
        w_df[["available_from", "w_rsi"]].sort_values("available_from"),
        left_on="d",
        right_on="available_from",
        direction="backward",
    )

    out: Dict[date, Dict[str, Any]] = {}
    for idx, row in enumerate(merged.itertuples(index=False)):
        if idx < max(cfg.ema_trend_period, 60) or pd.isna(row.w_rsi):
            continue
        spot = float(row.close)
        e20h = float(row.ema20_high)
        e20l = float(row.ema20_low)
        e200 = float(row.ema200)
        wrsi = float(row.w_rsi)
        out[row.trade_d] = {
            "spot": spot,
            "hv20": float(row.hv20) if pd.notna(row.hv20) else 0.25,
            "entry_signal": (wrsi > cfg.rsi_threshold) and (spot > e20h) and (spot > e200),
            "exit_signal": spot < e20l,
            "rank_score": (spot / e200 - 1.0) if e200 > 0 else 0.0,
        }
    return out


def run_hb_put_simulation(
    stock_dfs: Dict[str, pd.DataFrame],
    lot_by_sym: Dict[str, int],
    nifty_df: pd.DataFrame,
    vix_df: pd.DataFrame,
    cfg: HbPutSellerConfig,
    start_date: date,
    end_date: date,
    initial_capital: float = 2_500_000.0,
    vrp_mult: float = 1.15,
    slippage_pct_of_prem: float = 0.015,
) -> Dict[str, Any]:
    """Simulate HbPutSellerDesk daily 15:20 evaluation across [start_date, end_date]."""
    sym_tables = {sym: _prepare_hb_symbol_table(df, cfg) for sym, df in stock_dfs.items()}

    ndf = nifty_df.copy()
    ndts = pd.to_datetime(ndf["date"])
    if ndts.dt.tz is not None:
        ndts = ndts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    ndf["d"] = ndts.dt.date
    ndf = ndf.sort_values("d").drop_duplicates(subset=["d"]).reset_index(drop=True)
    ndf["ema50"] = ndf["close"].astype(float).ewm(span=50, adjust=False).mean()
    nifty_by_d = {r.d: (float(r.close), float(r.ema50)) for r in ndf.itertuples(index=False)}
    trade_dates = [d for d in sorted(nifty_by_d.keys()) if start_date <= d <= end_date]

    vdf = vix_df.copy()
    vdts = pd.to_datetime(vdf["date"])
    if vdts.dt.tz is not None:
        vdts = vdts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    vdf["d"] = vdts.dt.date
    vdf = vdf.sort_values("d").drop_duplicates(subset=["d"]).reset_index(drop=True)
    vdf["ma5"] = vdf["close"].astype(float).shift(1).rolling(5, min_periods=5).mean()
    vix_by_d = {r.d: (float(r.close), float(r.ma5) if pd.notna(r.ma5) else float(r.close)) for r in vdf.itertuples(index=False)}

    realized_equity = initial_capital
    positions: Dict[str, Dict[str, Any]] = {}
    nav_rows: List[Dict[str, Any]] = []
    trades: List[Dict[str, Any]] = []
    regime_blocked_days = 0
    margin_blocked_entries = 0

    for d_val in trade_dates:
        n_spot, n_ema50 = nifty_by_d.get(d_val, (0.0, 0.0))
        v_spot, v_ma5 = vix_by_d.get(d_val, (15.0, 15.0))

        # 1. Monitor exits
        for sym in list(positions.keys()):
            pos = positions[sym]
            snap = sym_tables.get(sym, {}).get(d_val)
            if snap is None:
                continue
            spot = snap["spot"]
            dte_rem = max(0, int(np.busday_count(d_val, pos["expiry"])))
            iv_cur = max(0.14, snap["hv20"] * vrp_mult)
            opt_px = black_76_price(spot, pos["strike"], max(float(dte_rem), 0.1), iv=iv_cur, opt_type="PE")
            pos["last_opt_px"] = opt_px

            cur_prof_pct = (pos["entry_price"] - opt_px) / pos["entry_price"] if pos["entry_price"] > 0 else 0.0
            if cur_prof_pct > pos["max_profit_pct"]:
                pos["max_profit_pct"] = cur_prof_pct

            tp_target = pos["entry_price"] * (1.0 - cfg.tp_credit_pct)
            exit_reason: Optional[str] = None
            if opt_px <= tp_target:
                exit_reason = f"TP_{int(round(cfg.tp_credit_pct * 100))}PCT"
            elif (
                cfg.trail_lock_trigger_pct > 0
                and pos["max_profit_pct"] >= cfg.trail_lock_trigger_pct
                and cur_prof_pct <= cfg.trail_lock_floor_pct
            ):
                exit_reason = "TRAIL_LOCK"
            elif dte_rem <= cfg.exit_dte:
                exit_reason = "PRE_EXPIRY"
            elif snap["exit_signal"]:
                exit_reason = "EMA20_LOW"

            if exit_reason is not None:
                slip_per_sh = max(0.05, 0.5 * (pos["entry_price"] + opt_px) * slippage_pct_of_prem)
                costs = calculate_trade_costs(
                    entry_price=pos["entry_price"],
                    exit_price=opt_px,
                    quantity=pos["qty"],
                    slippage_per_share=slip_per_sh,
                )
                realized_equity += costs["net_pnl"]
                trades.append(
                    {
                        "symbol": sym,
                        "entry_date": pos["entry_date"],
                        "exit_date": d_val,
                        "hold_days": (d_val - pos["entry_date"]).days,
                        "strike": pos["strike"],
                        "expiry": pos["expiry"],
                        "qty": pos["qty"],
                        "entry_px": pos["entry_price"],
                        "exit_px": opt_px,
                        "margin_rs": round(pos["margin_rs"], 0),
                        "gross_pnl": costs["gross_pnl"],
                        "costs": costs["total_costs"],
                        "net_pnl": costs["net_pnl"],
                        "exit_reason": exit_reason,
                    }
                )
                positions.pop(sym, None)

        # 2. Entry scan
        can_enter = True
        if cfg.skip_event_days and event_day_name(d_val) is not None:
            can_enter = False
        if can_enter and cfg.nifty_ema50_gate and n_spot <= n_ema50:
            can_enter = False
        if can_enter and cfg.vix_spike_block:
            if v_spot > cfg.vix_max_level or (v_ma5 > 0 and v_spot > v_ma5 * cfg.vix_spike_ratio):
                can_enter = False
        if not can_enter:
            regime_blocked_days += 1

        if can_enter and len(positions) < cfg.max_positions:
            cands: List[Tuple[float, str, Dict[str, Any]]] = []
            for sym, table in sym_tables.items():
                if sym in positions:
                    continue
                snap = table.get(d_val)
                if snap is not None and snap["entry_signal"] and not snap["exit_signal"]:
                    cands.append((snap["rank_score"], sym, snap))
            cands.sort(key=lambda x: x[0], reverse=True)

            cur_margin = sum(p["margin_rs"] for p in positions.values())
            sec_counts: Dict[str, int] = {}
            for p_open in positions.values():
                p_sec = str(p_open.get("sector", "OTHER"))
                sec_counts[p_sec] = sec_counts.get(p_sec, 0) + 1
            for _, sym, snap in cands:
                if len(positions) >= cfg.max_positions:
                    break
                sec = KNOWN_FNO_SECTORS.get(sym, "OTHER")
                if cfg.max_per_sector > 0 and sec_counts.get(sec, 0) >= cfg.max_per_sector:
                    continue
                lot_size = lot_by_sym.get(sym, 0)
                if lot_size <= 0:
                    continue
                spot = snap["spot"]
                qty = lot_size * cfg.lots_per_stock
                expiry, dte_t = _select_monthly_expiry(d_val, cfg.min_entry_dte)
                target_k = spot * (1.0 - cfg.otm_pct)
                step = 50.0 if spot >= 2000 else (20.0 if spot >= 500 else (10.0 if spot >= 200 else 5.0))
                strike = round(target_k / step) * step
                iv_entry = max(0.14, snap["hv20"] * vrp_mult)
                entry_px = black_76_price(spot, strike, float(dte_t), iv=iv_entry, opt_type="PE")
                credit_rs = entry_px * qty
                if credit_rs < cfg.min_credit_rs:
                    continue
                est_margin = strike * qty * cfg.nrml_margin_pct
                if cfg.max_total_margin_rs > 0 and (cur_margin + est_margin) > cfg.max_total_margin_rs:
                    margin_blocked_entries += 1
                    continue
                cur_margin += est_margin
                sec_counts[sec] = sec_counts.get(sec, 0) + 1
                positions[sym] = {
                    "symbol": sym,
                    "sector": sec,
                    "entry_date": d_val,
                    "expiry": expiry,
                    "strike": strike,
                    "qty": qty,
                    "entry_price": entry_px,
                    "last_opt_px": entry_px,
                    "iv": iv_entry,
                    "max_profit_pct": 0.0,
                    "margin_rs": est_margin,
                }

        unrealized = sum((p["entry_price"] - p["last_opt_px"]) * p["qty"] for p in positions.values())
        nav = realized_equity + unrealized
        margin_used = sum(p["margin_rs"] for p in positions.values())
        nav_rows.append({"date": d_val, "nav": round(nav, 2), "open_pos": len(positions), "margin_used": round(margin_used, 0)})

    nav_df = pd.DataFrame(nav_rows)
    tdf = pd.DataFrame(trades)
    n0, n1 = float(nav_df["nav"].iloc[0]), float(nav_df["nav"].iloc[-1])
    rets = nav_df["nav"].pct_change().dropna()
    sharpe = (float(rets.mean()) / float(rets.std()) * math.sqrt(252.0)) if len(rets) > 2 and rets.std() > 0 else 0.0
    max_dd = float(((nav_df["nav"].cummax() - nav_df["nav"]) / nav_df["nav"].cummax()).max() * 100.0)
    wins = int((tdf["net_pnl"] > 0).sum()) if not tdf.empty else 0
    pos_s = float(tdf.loc[tdf["net_pnl"] > 0, "net_pnl"].sum()) if not tdf.empty else 0.0
    neg_s = float(abs(tdf.loc[tdf["net_pnl"] < 0, "net_pnl"].sum())) if not tdf.empty else 0.0
    pf = round(pos_s / neg_s, 2) if neg_s > 0 else 99.9

    return {
        "nav_df": nav_df,
        "trades_df": tdf,
        "summary": {
            "trades": len(tdf),
            "open": len(positions),
            "win%": round(wins / len(tdf) * 100.0, 1) if not tdf.empty else 0.0,
            "PF": pf,
            "ret%": round((n1 / n0 - 1.0) * 100.0, 2),
            "Sharpe": round(sharpe, 2),
            "MaxDD%": round(max_dd, 2),
            "net_PnL": round(n1 - n0, 0),
            "costs": round(float(tdf["costs"].sum()), 0) if not tdf.empty else 0.0,
            "max_margin_L": round(float(nav_df["margin_used"].max()) / 1e5, 2),
            "regime_blk_d": regime_blocked_days,
            "margin_blk": margin_blocked_entries,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="1-Year Black-76 Backtest of hb-put-seller-desk")
    parser.add_argument("--capital", type=float, default=2_500_000.0)
    parser.add_argument("--force-fetch", action="store_true")
    args = parser.parse_args()

    data_dir = ROOT_DIR / "data"
    u_data = json.loads((data_dir / "hb_top50_fno_universe.json").read_text(encoding="utf-8"))
    stocks = u_data["stocks"]
    lot_by_sym = {str(s["symbol"]).upper(): int(s["lot_size"]) for s in stocks}

    stock_dfs, nifty_df, vix_df = _fetch_hb_data(stocks, data_dir, force_fetch=args.force_fetch)
    start_d = date(2025, 12, 16)
    end_d = date(2026, 12, 16)

    configs = [
        (
            "HB_Put_Compose_5%OTM_Gates",
            HbPutSellerConfig(
                max_positions=12,
                lots_per_stock=1,
                otm_pct=0.05,
                tp_credit_pct=0.55,
                max_total_margin_rs=1_700_000.0,
                max_per_sector=3,
                trail_lock_trigger_pct=0.40,
                trail_lock_floor_pct=0.15,
                nifty_ema50_gate=True,
                vix_spike_block=True,
                vix_max_level=20.0,
                skip_event_days=True,
            ),
        ),
        (
            "HB_Put_NoGates_5%OTM",
            HbPutSellerConfig(
                max_positions=12,
                lots_per_stock=1,
                otm_pct=0.05,
                tp_credit_pct=0.55,
                max_total_margin_rs=1_700_000.0,
                max_per_sector=3,
                trail_lock_trigger_pct=0.40,
                trail_lock_floor_pct=0.15,
                nifty_ema50_gate=False,
                vix_spike_block=False,
                skip_event_days=True,
            ),
        ),
    ]

    rows = []
    for label, cfg in configs:
        res = run_hb_put_simulation(
            stock_dfs, lot_by_sym, nifty_df, vix_df, cfg, start_d, end_d, initial_capital=args.capital
        )
        rows.append({"variant": label, **res["summary"]})
        tdf = res["trades_df"]
        if not tdf.empty:
            print(f"\n--- {label} Exit Reasons ---")
            print(tdf.groupby("exit_reason").agg(trades=("net_pnl", "count"), win_pct=("net_pnl", lambda x: round((x > 0).mean() * 100, 1)), net_pnl=("net_pnl", "sum")).round(1))

    print("\n=== HB PUT SELLER DESK (2025-12-16 to 2026-12-16, Black-76 Synthetic IV) ===")
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
