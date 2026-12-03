"""Model-based backtest of the opening-range directional option-selling rules.

The repository contains NIFTY spot/VIX bars but no historical option quotes.
Option fills are therefore Black-76 estimates, not observed market fills.
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from datetime import date, time, timedelta
from pathlib import Path
from typing import Any, Callable

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strategy.backtest import get_weekly_expiry_for_date
from strategy.costs import calculate_trade_costs
from strategy.directional_orb_desk import compute_adx14, compute_mtf_rsi
from strategy.options_model import black_76_price, compute_fractional_dte

REQUIRED_BAR_COLUMNS = frozenset({"date", "open", "high", "low", "close"})
_LAST_THURSDAY_EXPIRY = date(2025, 8, 28)


@dataclass(frozen=True)
class Leg:
    side: str
    strike: float
    entry_time: pd.Timestamp
    entry_spot: float
    entry_premium: float
    hedge_strike: float | None = None
    hedge_entry: float = 0.0


def _default_expiry_weekday(day: date) -> int:
    """Return NIFTY weekly expiry weekday (Thursday prior to Sep 2025, Tuesday after)."""
    return 3 if day <= _LAST_THURSDAY_EXPIRY else 1


def _expiry_for(
    day: date,
    skip_0_1_dte: bool = False,
    expiry_resolver: Callable[[date], int | tuple[date, bool]] | None = None,
) -> date:
    if expiry_resolver is not None:
        expiry, is_0dte = get_weekly_expiry_for_date(day, expiry_weekday=expiry_resolver)
        if skip_0_1_dte and not is_0dte and (expiry - day).days <= 1:
            expiry += timedelta(days=7)
        return expiry

    weekday = _default_expiry_weekday(day)
    days_to_expiry = (weekday - day.weekday()) % 7
    expiry = day + timedelta(days=days_to_expiry)
    if skip_0_1_dte and (expiry - day).days <= 1:
        expiry += timedelta(days=7)
    return expiry


def _nearest_strike(spot: float, step: int) -> int:
    return int(math.floor(spot / step + 0.5) * step)


def _iv_by_day(spot: pd.DataFrame, vix: pd.DataFrame | None, fallback: float) -> dict[date, float]:
    ivs: dict[date, float] = {}
    if vix is not None and not vix.empty:
        x = vix.copy()
        x["date"] = pd.to_datetime(x["date"])
        if x["date"].dt.tz is not None:
            x["date"] = x["date"].dt.tz_localize(None)
        x["day"] = x["date"].dt.date
        for d, g in x.groupby("day", sort=True):
            # Use the prior session's closing India VIX to avoid same-day lookahead.
            ivs[d] = float(g.sort_values("date").iloc[-1]["vix"]) / 100.0
    result: dict[date, float] = {}
    prior = fallback
    for d in sorted(spot["date"].dt.date.unique()):
        result[d] = prior
        if d in ivs:
            prior = ivs[d]
    return result


def _price(
    spot: float,
    strike: float,
    side: str,
    ts: pd.Timestamp,
    iv: float,
    expiry: date,
    r: float = 0.065,
) -> float:
    dte = compute_fractional_dte(expiry, ts.to_pydatetime())
    return black_76_price(spot, strike, dte, iv, r, side)


def _select_hedge(
    spot: float,
    side: str,
    ts: pd.Timestamp,
    iv: float,
    step: int,
    expiry: date,
    target_premium: float = 20.0,
) -> tuple[int, float]:
    # Same option side, progressively farther OTM; choose modeled premium nearest target.
    atm = _nearest_strike(spot, step)
    candidates: list[tuple[float, int, float]] = []
    for distance in range(1, 81):
        strike = atm + (distance * step if side == "CE" else -distance * step)
        premium = _price(spot, strike, side, ts, iv, expiry)
        candidates.append((abs(premium - target_premium), strike, premium))
    _, strike, premium = min(candidates)
    return strike, premium


def _make_leg(
    side: str,
    spot: float,
    ts: pd.Timestamp,
    iv: float,
    step: int,
    hedge: bool,
    expiry: date,
) -> Leg:
    strike = _nearest_strike(spot, step)
    premium = _price(spot, strike, side, ts, iv, expiry)
    hedge_strike, hedge_premium = (
        _select_hedge(spot, side, ts, iv, step, expiry) if hedge else (None, 0.0)
    )
    return Leg(side, float(strike), ts, spot, premium, hedge_strike, hedge_premium)


def _close_leg(
    leg: Leg,
    spot: float,
    ts: pd.Timestamp,
    iv: float,
    qty: int,
    slippage: float,
    reason: str,
    trade_no: int,
    day: date,
    range_high: float,
    range_low: float,
    expiry: date,
) -> dict[str, Any]:
    exit_premium = _price(spot, leg.strike, leg.side, ts, iv, expiry)
    costs = calculate_trade_costs(leg.entry_premium, exit_premium, qty, slippage, trade_date=day)
    hedge_exit = (
        _price(spot, leg.hedge_strike, leg.side, ts, iv, expiry)
        if leg.hedge_strike is not None
        else 0.0
    )
    # Long hedge leg: bought at hedge_entry, sold to close at hedge_exit.
    hedge_costs = (
        calculate_trade_costs(hedge_exit, leg.hedge_entry, qty, slippage, trade_date=day)
        if leg.hedge_strike is not None
        else {"gross_pnl": 0.0, "total_costs": 0.0}
    )
    gross_pnl = round(costs["gross_pnl"] + hedge_costs["gross_pnl"], 2)
    fees_slippage = round(costs["total_costs"] + hedge_costs["total_costs"], 2)
    net_pnl = round(gross_pnl - fees_slippage, 2)
    return {
        "date": day.isoformat(),
        "trade_number": trade_no,
        "entry_time": leg.entry_time.strftime("%H:%M"),
        "exit_time": ts.strftime("%H:%M"),
        "direction": "Bullish" if leg.side == "PE" else "Bearish",
        "option_side": leg.side,
        "strike": leg.strike,
        "lot_size": qty,
        "entry_spot": leg.entry_spot,
        "exit_spot": round(spot, 2),
        "range_high": round(range_high, 2),
        "range_low": round(range_low, 2),
        "entry_premium_model": round(leg.entry_premium, 2),
        "exit_premium_model": round(exit_premium, 2),
        "gross_pnl": gross_pnl,
        "fees_slippage": fees_slippage,
        "net_pnl": net_pnl,
        "exit_reason": reason,
        "hedge_strike": leg.hedge_strike,
        "hedge_entry_model": round(leg.hedge_entry, 2) if leg.hedge_strike is not None else None,
        "hedge_exit_model": round(hedge_exit, 2) if leg.hedge_strike is not None else None,
    }


def _validate_bars(df: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_BAR_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Input bars missing required columns: {sorted(missing)}")
    bars = df.copy()
    bars["date"] = pd.to_datetime(bars["date"])
    if bars["date"].dt.tz is not None:
        bars["date"] = bars["date"].dt.tz_localize(None)
    return bars.sort_values("date")


def _prepare_indicators(bars: pd.DataFrame) -> pd.DataFrame:
    """Attach continuous 5m EMA(9/21), ADX(14), and MTF RSI(5m/15m) columns."""
    df = compute_mtf_rsi(bars, now_dt=None)
    df["date"] = df["dt"]
    df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()
    df["ema21"] = df["close"].ewm(span=21, adjust=False).mean()
    df["adx14"] = compute_adx14(df)
    df["tp"] = (df["high"] + df["low"] + df["close"]) / 3.0
    return df


def backtest(
    df: pd.DataFrame,
    *,
    step: int = 50,
    lot_size: int = 65,
    cutoff: str = "15:15",
    entry_cutoff: str | None = "15:00",
    max_daily_loss_rs: float = 0.0,
    skip_0_1_dte: bool = False,
    use_hedge: bool = False,
    use_trend_filters: bool = True,
    min_adx: float = 20.0,
    use_rsi_filter: bool = True,
    iv_fallback: float = 0.15,
    slippage: float = 0.5,
    vix: pd.DataFrame | None = None,
    expiry_resolver: Callable[[date], int | tuple[date, bool]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the 09:20-09:30 opening-range break + single-reversal option-selling backtest."""
    bars = _prepare_indicators(_validate_bars(df))
    cutoff_t = time.fromisoformat(cutoff)
    entry_cutoff_t = time.fromisoformat(entry_cutoff) if entry_cutoff else cutoff_t
    iv_map = _iv_by_day(bars, vix, iv_fallback)
    trades: list[dict[str, Any]] = []

    for day, session in bars.groupby(bars["date"].dt.date, sort=True):
        session = session.set_index("date").sort_index()
        session["twap"] = session["tp"].expanding().mean()
        # Bars timestamped 09:20 and 09:25 are range candles; 09:15 is ignored.
        range_bars = session[(session.index.time >= time(9, 20)) & (session.index.time < time(9, 30))]
        if len(range_bars) != 2:
            continue
        rh, rl = float(range_bars["high"].max()), float(range_bars["low"].min())
        eligible = session[(session.index.time >= time(9, 30)) & (session.index.time < cutoff_t)]
        items = list(eligible.itertuples(index=True))
        if len(items) < 2:
            continue

        iv = max(0.01, iv_map.get(day, iv_fallback))
        expiry = _expiry_for(day, skip_0_1_dte, expiry_resolver)

        position: Leg | None = None
        trades_today = 0
        breakout_direction: str | None = None
        day_realized_pnl = 0.0

        # Entry signals are candle closes; fills occur at the next bar open.
        signal_index: int | None = None
        for i in range(len(items) - 1):
            bar = items[i]
            next_ts = items[i + 1].Index
            if next_ts.time() >= entry_cutoff_t:
                break
            close_px = float(bar.close)
            twap = float(bar.twap)
            ema9 = float(bar.ema9)
            ema21 = float(bar.ema21)
            adx14 = float(bar.adx14)
            rsi5 = float(bar.rsi5)
            rsi15 = float(bar.rsi15)

            if min_adx > 0 and adx14 < min_adx:
                continue

            signal_specs = (
                ("PE", close_px > rh, close_px > twap and ema9 > ema21, rsi5 > rsi15 and rsi5 > 50.0),
                ("CE", close_px < rl, close_px < twap and ema9 < ema21, rsi5 < rsi15 and rsi5 < 50.0),
            )
            for side, orb_ok, trend_ok, rsi_ok in signal_specs:
                if not orb_ok:
                    continue
                if use_trend_filters and not trend_ok:
                    continue
                if use_rsi_filter and not rsi_ok:
                    continue
                breakout_direction, signal_index = side, i
                break
            if signal_index is not None:
                break

        if signal_index is not None and breakout_direction is not None:
            entry_bar = items[signal_index + 1]
            et = entry_bar.Index
            if et.time() < entry_cutoff_t:
                position = _make_leg(
                    breakout_direction, float(entry_bar.open), et, iv, step, use_hedge, expiry
                )
                trades_today = 1
                start_idx = signal_index + 1
            else:
                start_idx = len(items)
        else:
            start_idx = len(items)

        # Spot boundary stops are evaluated on each candle's OHLC. If breached,
        # fill at boundary (gap-through fills at the worse opening spot).
        # Note: on a reversal at bar `i`, Trade 2 is evaluated from `i + 1` onward
        # because 5-minute OHLC bars do not record intrabar tick ordering.
        i = start_idx
        while position is not None and i < len(items):
            bar = items[i]
            ts = bar.Index
            if ts.time() >= cutoff_t:
                break
            stop_level = rl if position.side == "PE" else rh
            bar_open = float(bar.open)
            breached = float(bar.low) <= stop_level if position.side == "PE" else float(bar.high) >= stop_level
            if breached:
                if position.side == "PE":
                    stop_spot = min(bar_open, stop_level) if bar_open <= stop_level else stop_level
                    reason = "Spot stop: Range_Low"
                else:
                    stop_spot = max(bar_open, stop_level) if bar_open >= stop_level else stop_level
                    reason = "Spot stop: Range_High"
                closed = _close_leg(
                    position, stop_spot, ts, iv, lot_size, slippage, reason, trades_today, day, rh, rl, expiry
                )
                trades.append(closed)
                day_realized_pnl += float(closed["net_pnl"])
                position = None
                can_reverse = (
                    trades_today == 1
                    and ts.time() < entry_cutoff_t
                    and (max_daily_loss_rs <= 0.0 or day_realized_pnl > -max_daily_loss_rs)
                )
                if can_reverse:
                    reverse_side = "CE" if breakout_direction == "PE" else "PE"
                    position = _make_leg(reverse_side, stop_spot, ts, iv, step, use_hedge, expiry)
                    trades_today = 2
                else:
                    break
            i += 1

        if position is not None:
            # Square off at the last available bar before configured cutoff.
            last_bar = items[-1]
            close_ts = last_bar.Index + pd.Timedelta(minutes=5)
            reason = f"EOD {cutoff}" if close_ts.time() >= cutoff_t else "Session end (last available bar)"
            trades.append(
                _close_leg(
                    position,
                    float(last_bar.close),
                    close_ts,
                    iv,
                    lot_size,
                    slippage,
                    reason,
                    trades_today,
                    day,
                    rh,
                    rl,
                    expiry,
                )
            )

    ledger = pd.DataFrame(trades)
    if ledger.empty:
        return ledger, pd.DataFrame()
    ledger["equity"] = ledger["net_pnl"].cumsum()
    daily = ledger.groupby("date", as_index=False).agg(net_pnl=("net_pnl", "sum"), trades=("trade_number", "count"))
    return ledger, daily


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--underlying",
        choices=["NIFTY"],
        default="NIFTY",
        help="Only NIFTY has matching 5-minute spot/VIX history in this workspace",
    )
    p.add_argument("--input", type=Path, default=ROOT / "data" / "nifty_5m_3y.parquet")
    p.add_argument("--vix", type=Path, default=ROOT / "data" / "nifty_vix_5m.parquet")
    p.add_argument("--strike-step", type=int, default=None)
    p.add_argument("--lot-size", type=int, default=65)
    p.add_argument("--cutoff", choices=["15:15", "15:25"], default="15:15")
    p.add_argument("--entry-cutoff", default="15:00", help="Latest time for new entries/reversals (HH:MM)")
    p.add_argument("--max-daily-loss-rs", type=float, default=0.0, help="Skip reversal if realized loss reaches this Rs cap (0 = disabled)")
    p.add_argument("--skip-0-1-dte", action="store_true")
    p.add_argument("--use-hedge", action="store_true")
    p.add_argument("--no-trend-filters", action="store_true", help="Disable intraday TWAP and EMA(9/21) alignment")
    p.add_argument("--min-adx", type=float, default=20.0, help="Minimum 5m ADX(14) at signal bar (0 = disabled)")
    p.add_argument("--no-rsi-filter", action="store_true", help="Disable MTF RSI (5m vs 15m and 50) alignment")
    p.add_argument("--iv-fallback", type=float, default=0.15)
    p.add_argument("--slippage", type=float, default=0.5)
    p.add_argument("--trades-out", type=Path, default=ROOT / "data" / "orb_option_seller_trades.csv")
    p.add_argument("--daily-out", type=Path, default=ROOT / "data" / "orb_option_seller_daily.csv")
    args = p.parse_args()
    step = args.strike_step or 50
    source = pd.read_parquet(args.input)
    vix = pd.read_parquet(args.vix) if args.underlying == "NIFTY" and args.vix.exists() else None
    trades, daily = backtest(
        source,
        step=step,
        lot_size=args.lot_size,
        cutoff=args.cutoff,
        entry_cutoff=args.entry_cutoff,
        max_daily_loss_rs=args.max_daily_loss_rs,
        skip_0_1_dte=args.skip_0_1_dte,
        use_hedge=args.use_hedge,
        use_trend_filters=not args.no_trend_filters,
        min_adx=args.min_adx,
        use_rsi_filter=not args.no_rsi_filter,
        iv_fallback=args.iv_fallback,
        slippage=args.slippage,
        vix=vix,
    )
    args.trades_out.parent.mkdir(parents=True, exist_ok=True)
    trades.to_csv(args.trades_out, index=False)
    daily.to_csv(args.daily_out, index=False)
    if trades.empty:
        print("No trades. Check that the input includes complete 09:20 and 09:25 candles.")
        return 0
    equity = daily["net_pnl"].cumsum()
    dd = equity - equity.cummax()
    win_days = int((daily.net_pnl > 0).sum())
    gross_profit = float(trades.loc[trades.net_pnl > 0, "net_pnl"].sum())
    gross_loss = abs(float(trades.loc[trades.net_pnl < 0, "net_pnl"].sum()))
    print(f"Underlying: {args.underlying} | Data: {source.date.min()} to {source.date.max()} | bars: {len(source)}")
    print(f"Trades: {len(trades)} | Days: {len(daily)} | Winning days: {win_days} ({100 * win_days / len(daily):.1f}%)")
    print(f"Gross P&L (modeled option marks): Rs {trades.gross_pnl.sum():,.2f}")
    print(f"Estimated fees + slippage: Rs {trades.fees_slippage.sum():,.2f}")
    print(
        f"Net P&L: Rs {trades.net_pnl.sum():,.2f} | "
        f"Profit factor: {gross_profit / gross_loss if gross_loss else float('inf'):.2f} | "
        f"Max drawdown: Rs {dd.min():,.2f}"
    )
    print(f"Trade log: {args.trades_out}\nDaily log: {args.daily_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
