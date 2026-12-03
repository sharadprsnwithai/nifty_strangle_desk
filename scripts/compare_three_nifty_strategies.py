"""Apple-to-apple NIFTY comparison: 10 AM strangle, production 30m ORB, range-break seller."""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
import sys
from datetime import date, time, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.backtest_directional_orb import run_directional_orb_backtest
from scripts.backtest_orb_option_seller import backtest as run_range_break
from strategy.backtest import run_backtest_simulation


DATA = ROOT / "data" / "nifty_5m_3y.parquet"
LOT_SIZE = 65
IV = 0.13
SLIPPAGE = 0.50


def _expiry_resolver(session_days: list[date]):
    """Build historical weekly expiries from NIFTY sessions, including holiday shifts."""
    start, end = min(session_days), max(session_days) + timedelta(days=14)
    transition_last_thursday = date(2025, 8, 28)
    first_tuesday_expiry = date(2025, 9, 2)
    nominal = []
    day = start - timedelta(days=7)
    while day <= end:
        if (day.weekday() == 3 and day <= transition_last_thursday) or (
            day.weekday() == 1 and day >= first_tuesday_expiry
        ):
            nominal.append(day)
        day += timedelta(days=1)

    # NSE moves an expiry that falls on a non-trading day to the preceding session.
    actual_expiries = []
    for expiry in nominal:
        if expiry > session_days[-1]:
            # The last few trades need a subsequent option expiry beyond the
            # spot-history endpoint; retain its scheduled weekday in that tail.
            adjusted = expiry
        else:
            pos = bisect_right(session_days, expiry) - 1
            adjusted = session_days[pos] if pos >= 0 else None
        if adjusted is not None:
            if not actual_expiries or actual_expiries[-1] != adjusted:
                actual_expiries.append(adjusted)

    def resolve(trade_day: date) -> tuple[date, bool]:
        pos = bisect_left(actual_expiries, trade_day)
        zero_dte = pos < len(actual_expiries) and actual_expiries[pos] == trade_day
        if zero_dte:
            pos += 1  # Existing project convention rolls a 0-DTE entry to next week.
        if pos >= len(actual_expiries):
            raise ValueError(f"No expiry found after {trade_day}")
        return actual_expiries[pos], zero_dte

    return resolve


def _daily_series(trades: list[dict], pnl_key: str = "net_pnl") -> pd.Series:
    if not trades:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    frame = pd.DataFrame(trades)
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    return frame.groupby("date")[pnl_key].sum().astype(float)


def _metrics(name: str, daily: pd.Series, trades: int, fees: float, sessions: int) -> dict:
    daily = daily.sort_index()
    equity = daily.cumsum()
    drawdown = equity - equity.cummax().clip(lower=0)
    active = daily[daily != 0]
    wins = active[active > 0]
    losses = active[active < 0]
    profit_factor = wins.sum() / abs(losses.sum()) if len(losses) else float("inf")
    monthly = daily.groupby(daily.index.to_period("M")).sum()
    return {
        "strategy": name,
        "sessions_in_sample": sessions,
        "active_days": len(active),
        "trades_or_entries": trades,
        "profitable_days": int((active > 0).sum()),
        "profitable_day_rate_pct": round(100 * (active > 0).mean(), 1) if len(active) else 0.0,
        "net_pnl_rs": round(float(daily.sum()), 2),
        "estimated_costs_rs": round(float(fees), 2),
        "profit_factor_daily": round(float(profit_factor), 2),
        "max_drawdown_rs": round(float(drawdown.min()), 2),
        "net_to_max_drawdown": round(float(daily.sum()) / abs(float(drawdown.min())), 2) if drawdown.min() < 0 else None,
        "worst_day_rs": round(float(active.min()), 2) if len(active) else 0.0,
        "best_day_rs": round(float(active.max()), 2) if len(active) else 0.0,
        "losing_months": int((monthly < 0).sum()),
        "months": len(monthly),
    }


def _fees(trades: list[dict], fields: tuple[str, ...]) -> float:
    return sum(float(t.get(key, 0.0) or 0.0) for t in trades for key in fields)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", type=int, choices=[1, 2, 3], default=1)
    args = parser.parse_args()
    bars = pd.read_parquet(DATA)
    bars["date"] = pd.to_datetime(bars["date"])
    end = bars["date"].max().date()
    start = end.replace(year=end.year - args.years)
    bars = bars[bars["date"].dt.date >= start].copy().sort_values("date")
    # Use identical observed timestamps/session set and a constant IV for all
    # three runs. This avoids same-candle VIX lookahead and IV-method differences.
    bars["vix"] = IV * 100.0
    sessions = bars["date"].dt.date.nunique()
    sessions_list = sorted(bars["date"].dt.date.unique())
    expiry_resolver = _expiry_resolver(sessions_list)
    out_summary = ROOT / "data" / f"nifty_three_strategy_comparison_{args.years}y.csv"
    out_daily = ROOT / "data" / f"nifty_three_strategy_comparison_daily_{args.years}y.csv"
    out_monthly = ROOT / "data" / f"nifty_three_strategy_comparison_monthly_{args.years}y.csv"

    strangle_result = run_backtest_simulation(
        bars_df=bars, slippage=SLIPPAGE, lots=1, lot_size=LOT_SIZE,
        iv=IV, expiry_weekday=expiry_resolver, strategy_max_loss=0.0,
        use_leg_sl=True, leg_sl_pct=0.70, trail_opposite_to_cost=False,
        roll_untested=True, entry_time=time(10, 0), exit_cutoff_time=time(15, 15),
        morning_filter=False, use_atr_strikes=True, atr_multiplier=1.25,
        per_bar_iv=False,
    )
    strangle_trades = strangle_result["trades"]

    orb_result = run_directional_orb_backtest(
        bars, lots=1, lot_size=LOT_SIZE, slippage=SLIPPAGE, iv=IV,
        expiry_weekday=expiry_resolver, orb_start_time=time(9, 15), orb_end_time=time(9, 45),
        entry_cutoff_time=time(13, 30), exit_cutoff_time=time(15, 15),
        otm_offset=100, hedge_width=0, leg_sl_pct=0.50,
        trail_to_cost_decay_pct=0.30, target_decay_pct=0.75,
        use_ema_exit=False, min_adx=18.0, max_orb_width_pct=0.0,
        use_rsi_filter=True, max_loss_rs=0.0, intrabar_exits=True,
    )
    orb_trades = orb_result["trades"]

    range_trades, _ = run_range_break(
        bars, step=50, lot_size=LOT_SIZE, cutoff="15:15",
        skip_0_1_dte=False, use_hedge=False, iv_fallback=IV,
        slippage=SLIPPAGE, vix=None, expiry_resolver=expiry_resolver,
    )
    range_trade_records = range_trades.to_dict("records") if not range_trades.empty else []

    names = {
        "10 AM ATR Short Strangle": (strangle_trades, ("taxes", "slippage")),
        "30m Production ORB Short Option": (orb_trades, ("total_costs",)),
        "09:30 Range Break + Reversal": (range_trade_records, ("fees_slippage",)),
    }
    all_dates = pd.DatetimeIndex(sorted(pd.to_datetime(bars["date"].dt.date.unique())))
    daily_columns = {"date": all_dates}
    summaries = []
    for name, (trades, fee_keys) in names.items():
        daily = _daily_series(trades).reindex(all_dates, fill_value=0.0)
        daily_columns[name] = daily.to_numpy()
        summaries.append(_metrics(name, daily, len(trades), _fees(trades, fee_keys), sessions))

    summary = pd.DataFrame(summaries)
    daily_table = pd.DataFrame(daily_columns)
    daily_table["month"] = pd.to_datetime(daily_table["date"]).dt.to_period("M").astype(str)
    monthly = daily_table.groupby("month").sum(numeric_only=True)
    monthly.index = monthly.index.astype(str)
    summary.to_csv(out_summary, index=False)
    daily_table.to_csv(out_daily, index=False)
    monthly.to_csv(out_monthly)

    print(f"NIFTY sample: {start} through {end} | {sessions} sessions")
    print(f"Shared assumptions: 1 lot (65 units/leg), 13% fixed IV, Rs {SLIPPAGE:.2f}/unit/side slippage, 15:15 exit, historical Thursday/Tuesday expiry with 0-DTE roll and holiday adjustment")
    print("Option prices: shared Black-76 model; taxes/charges: shared project cost function")
    print(summary.to_string(index=False))
    print(f"\nSummary: {out_summary}\nDaily: {out_daily}\nMonthly: {out_monthly}")


if __name__ == "__main__":
    main()
