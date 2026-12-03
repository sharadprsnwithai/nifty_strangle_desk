"""Historical options simulation engine for the 10:00 AM NIFTY Short Strangle."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from strategy.costs import calculate_trade_costs
from strategy.event_calendar import event_day_name
from strategy.options_model import black_76_price, compute_fractional_dte
from strategy.specs import (
    DEFAULT_ATR_MIN_DISTANCE_PTS,
    DEFAULT_DECAY_TARGET_MULT,
    DEFAULT_PORTFOLIO_MAX_LOSS_RS,
    get_underlying_spec,
)

logger = logging.getLogger("strategy.backtest")

_NIFTY_SPEC = get_underlying_spec("NIFTY")
_NIFTY_STRIKE_STEP = _NIFTY_SPEC.strike_step if _NIFTY_SPEC is not None else 50.0


@dataclass
class _BacktestLeg:
    opt_type: str
    strike: float
    entry_price: float
    sl_price: float
    target_price: float
    active: bool = True
    cost_trail_pending: bool = False
    exit_price: float = 0.0
    exit_reason: str = "TIME_EXIT"

    def __post_init__(self) -> None:
        if self.exit_price == 0.0:
            self.exit_price = self.entry_price

    def worst_best_spot(self, bar_high: float, bar_low: float) -> Tuple[float, float]:
        """Return `(worst_spot, best_spot)` for option price movement across a bar."""
        if self.opt_type == "CE":
            return bar_high, bar_low
        return bar_low, bar_high


def _empty_backtest_result() -> Dict[str, Any]:
    return {
        "summary": {
            "total_days_traded": 0,
            "win_days": 0,
            "loss_days": 0,
            "win_rate_pct": 0.0,
            "gross_pnl": 0.0,
            "net_pnl": 0.0,
            "total_taxes_and_brokerage": 0.0,
            "total_slippage": 0.0,
            "profit_factor": 0.0,
            "max_drawdown": 0.0,
            "avg_daily_net": 0.0,
        },
        "trades": [],
        "monthly": [],
    }


def get_weekly_expiry_for_date(
    d: date,
    expiry_weekday: int | Callable[[date], int | Tuple[date, bool]] = 1,
) -> Tuple[date, bool]:
    """
    Return `(target_expiry, is_zero_dte)`.
    NSE NIFTY weekly expiry is Tuesday (weekday 1); 0-DTE shifts to next week.
    """
    if callable(expiry_weekday):
        resolved = expiry_weekday(d)
        if isinstance(resolved, tuple):
            expiry, is_0dte = resolved
            return expiry, bool(is_0dte)
        expiry_weekday = int(resolved)
    days_to_expiry = (expiry_weekday - d.weekday()) % 7
    current_expiry = d + timedelta(days=days_to_expiry)
    if d == current_expiry:
        return d + timedelta(days=7), True
    return current_expiry, False


def select_strike_above_target(
    spot: float,
    dte_days: float,
    iv: float,
    opt_type: str,
    target_price: float = 30.0,
    r: float = 0.065,
) -> Tuple[float, float]:
    """Find strike in steps of 50 where theoretical price >= target_price (closest from above)."""
    atm_strike = round(spot / _NIFTY_STRIKE_STEP) * _NIFTY_STRIKE_STEP
    valid_strikes = []
    opt_type_upper = opt_type.upper()
    step = int(_NIFTY_STRIKE_STEP)

    if opt_type_upper == "CE":
        for s in range(int(atm_strike), int(atm_strike + 2500), step):
            p = black_76_price(spot, float(s), dte_days, iv, r, "CE")
            if p >= target_price:
                valid_strikes.append((p, float(s)))
        fallback_strike = atm_strike + _NIFTY_STRIKE_STEP
    else:
        for s in range(int(atm_strike), int(atm_strike - 2500), -step):
            p = black_76_price(spot, float(s), dte_days, iv, r, "PE")
            if p >= target_price:
                valid_strikes.append((p, float(s)))
        fallback_strike = atm_strike - _NIFTY_STRIKE_STEP

    if not valid_strikes:
        return fallback_strike, black_76_price(spot, fallback_strike, dte_days, iv, r, opt_type_upper)
    valid_strikes.sort(key=lambda x: x[0])
    return valid_strikes[0][1], valid_strikes[0][0]


def calculate_daily_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute shifted daily ATR on 5m bars aggregated by trade date (no lookahead bias)."""
    df_copy = df.copy()
    if "date" in df_copy.columns:
        df_copy["dt"] = pd.to_datetime(df_copy["date"])
    elif "timestamps" in df_copy.columns:
        df_copy["dt"] = pd.to_datetime(df_copy["timestamps"])
    else:
        df_copy["dt"] = pd.to_datetime(df_copy.index)
    df_copy["trade_date"] = df_copy["dt"].dt.date

    daily = df_copy.groupby("trade_date").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
    }).sort_index()

    prev_close = daily["close"].shift(1)
    tr1 = daily["high"] - daily["low"]
    tr2 = (daily["high"] - prev_close).abs()
    tr3 = (daily["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=1).mean().shift(1)


def _resolve_bar_iv(bar: Any, fallback: float, per_bar_iv: bool) -> float:
    if not per_bar_iv or "vix" not in bar:
        return fallback
    v = bar["vix"]
    return float(v) / 100.0 if pd.notna(v) and float(v) > 0 else fallback


def _select_entry_legs(
    t_date: date,
    spot_10am: float,
    entry_dte: float,
    iv: float,
    r: float,
    use_atr_strikes: bool,
    daily_atr: Optional[pd.Series],
    atr_multiplier: float,
    target_price: float,
    leg_sl_pct: float,
) -> Tuple[_BacktestLeg, _BacktestLeg]:
    if use_atr_strikes:
        current_atr = daily_atr.get(t_date, DEFAULT_ATR_MIN_DISTANCE_PTS) if daily_atr is not None else DEFAULT_ATR_MIN_DISTANCE_PTS
        if pd.isna(current_atr) or current_atr <= 0:
            current_atr = DEFAULT_ATR_MIN_DISTANCE_PTS
        strike_offset = max(current_atr * atr_multiplier, DEFAULT_ATR_MIN_DISTANCE_PTS)
        ce_strike = round((spot_10am + strike_offset) / _NIFTY_STRIKE_STEP) * _NIFTY_STRIKE_STEP
        pe_strike = round((spot_10am - strike_offset) / _NIFTY_STRIKE_STEP) * _NIFTY_STRIKE_STEP
        ce_entry = black_76_price(spot_10am, ce_strike, entry_dte, iv, r, "CE")
        pe_entry = black_76_price(spot_10am, pe_strike, entry_dte, iv, r, "PE")
    else:
        ce_strike, ce_entry = select_strike_above_target(spot_10am, entry_dte, iv, "CE", target_price, r)
        pe_strike, pe_entry = select_strike_above_target(spot_10am, entry_dte, iv, "PE", target_price, r)

    ce = _BacktestLeg(
        opt_type="CE",
        strike=ce_strike,
        entry_price=ce_entry,
        sl_price=round(ce_entry * (1.0 + leg_sl_pct), 2),
        target_price=round(ce_entry * DEFAULT_DECAY_TARGET_MULT, 2),
    )
    pe = _BacktestLeg(
        opt_type="PE",
        strike=pe_strike,
        entry_price=pe_entry,
        sl_price=round(pe_entry * (1.0 + leg_sl_pct), 2),
        target_price=round(pe_entry * DEFAULT_DECAY_TARGET_MULT, 2),
    )
    return ce, pe


def _apply_portfolio_stop_on_bar(
    ce: _BacktestLeg,
    pe: _BacktestLeg,
    bar_close_spot: float,
    curr_dte: float,
    iv: float,
    r: float,
    total_qty: int,
    effective_max_loss: Optional[float],
    use_leg_sl: bool,
    trail_opposite_to_cost: bool,
) -> Tuple[bool, bool]:
    """Return `(should_break_day, single_leg_exited_this_bar)` for the 5m strategy max-loss guard."""
    if not (ce.active or pe.active) or effective_max_loss is None:
        return False, False

    ce_px = black_76_price(bar_close_spot, ce.strike, curr_dte, iv, r, "CE") if ce.active else ce.exit_price
    pe_px = black_76_price(bar_close_spot, pe.strike, curr_dte, iv, r, "PE") if pe.active else pe.exit_price
    current_loss = ((ce_px - ce.entry_price) + (pe_px - pe.entry_price)) * total_qty
    if current_loss < effective_max_loss:
        return False, False

    if not use_leg_sl:
        for leg, px in ((ce, ce_px), (pe, pe_px)):
            if leg.active:
                leg.active = False
                leg.exit_price = round(px, 2)
                leg.exit_reason = "STRATEGY_MAX_LOSS_10K"
        return True, False

    if ce.active and pe.active:
        ce_loss = (ce_px - ce.entry_price) * total_qty
        pe_loss = (pe_px - pe.entry_price) * total_qty
        losing, losing_px, winning, winning_px = (
            (ce, ce_px, pe, pe_px) if ce_loss > pe_loss else (pe, pe_px, ce, ce_px)
        )
        losing.active = False
        losing.exit_price = round(losing_px, 2)
        losing.exit_reason = "SINGLE_LEG_10K_EXIT"
        if trail_opposite_to_cost and winning.active:
            winning.cost_trail_pending = True
            if winning_px < winning.entry_price:
                winning.sl_price = winning.entry_price
        return False, True

    for leg, px in ((ce, ce_px), (pe, pe_px)):
        if leg.active:
            leg.active = False
            leg.exit_price = round(px, 2)
            leg.exit_reason = "STRATEGY_MAX_LOSS_10K"
            return True, False
    return False, False


def _evaluate_leg_on_bar(
    leg: _BacktestLeg,
    other: _BacktestLeg,
    trade_date: date,
    bar_high: float,
    bar_low: float,
    bar_close: float,
    curr_dte: float,
    iv: float,
    r: float,
    total_qty: int,
    slippage: float,
    leg_sl_pct: float,
    use_leg_sl: bool,
    trail_opposite_to_cost: bool,
    roll_untested: bool,
    rolled_today: bool,
) -> Tuple[bool, bool, float, float, float]:
    """
    Evaluate stop-loss and decay-target transitions for one option leg.
    Returns `(stopped_this_bar, rolled_today, roll_gross, roll_taxes, roll_slip)`.
    """
    stopped_this_bar = False
    roll_gross = 0.0
    roll_taxes = 0.0
    roll_slip = 0.0
    worst_spot, best_spot = leg.worst_best_spot(bar_high, bar_low)

    if leg.active and use_leg_sl:
        max_price = black_76_price(worst_spot, leg.strike, curr_dte, iv, r, leg.opt_type)
        if max_price >= leg.sl_price:
            leg.active = False
            leg.exit_price = leg.sl_price
            leg.exit_reason = "STOP_LOSS"
            stopped_this_bar = True
            if trail_opposite_to_cost and other.active:
                other.cost_trail_pending = True
                if black_76_price(bar_close, other.strike, curr_dte, iv, r, other.opt_type) < other.entry_price:
                    other.sl_price = other.entry_price

    if leg.active:
        min_price = black_76_price(best_spot, leg.strike, curr_dte, iv, r, leg.opt_type)
        if min_price <= leg.target_price:
            leg.active = False
            leg.exit_price = leg.target_price
            leg.exit_reason = "DECAY_TARGET"
            if other.active:
                other_px = black_76_price(bar_close, other.strike, curr_dte, iv, r, other.opt_type)
                comb_pnl = ((leg.entry_price - leg.target_price) + (other.entry_price - other_px)) * total_qty
                if roll_untested and comb_pnl <= 0 and not rolled_today:
                    rc = calculate_trade_costs(leg.entry_price, leg.target_price, total_qty, slippage_per_share=slippage, trade_date=trade_date)
                    roll_gross = rc["gross_pnl"]
                    roll_taxes = rc["statutory_taxes"]
                    roll_slip = rc["total_slippage"]
                    leg.strike = round(bar_close / _NIFTY_STRIKE_STEP) * _NIFTY_STRIKE_STEP
                    leg.entry_price = black_76_price(bar_close, leg.strike, curr_dte, iv, r, leg.opt_type)
                    leg.sl_price = round(leg.entry_price * (1.0 + leg_sl_pct), 2)
                    leg.target_price = round(leg.entry_price * DEFAULT_DECAY_TARGET_MULT, 2)
                    leg.active = True
                    leg.exit_price = leg.entry_price
                    leg.exit_reason = "TIME_EXIT"
                    rolled_today = True
                elif not use_leg_sl:
                    other.active = False
                    other.exit_price = round(other_px, 2)
                    other.exit_reason = "CO_TARGET_EXIT"

    return stopped_this_bar, rolled_today, roll_gross, roll_taxes, roll_slip


def _simulate_single_day(
    t_date: date,
    day_df: pd.DataFrame,
    daily_atr: Optional[pd.Series],
    default_iv: float,
    slippage: float,
    total_qty: int,
    r: float,
    expiry_weekday: int | Callable[[date], int | Tuple[date, bool]],
    strategy_max_loss: Optional[float],
    use_leg_sl: bool,
    leg_sl_pct: float,
    trail_opposite_to_cost: bool,
    roll_untested: bool,
    entry_time: time,
    exit_cutoff_time: time,
    morning_filter: bool,
    morning_filter_threshold_pct: float,
    use_atr_strikes: bool,
    atr_multiplier: float,
    target_price: float,
    per_bar_iv: bool,
) -> Optional[Dict[str, Any]]:
    if "vix" in day_df.columns and not day_df.empty:
        v_val = day_df["vix"].iloc[0]
        iv = float(v_val) / 100.0 if pd.notna(v_val) and float(v_val) > 0 else default_iv
    else:
        iv = default_iv

    if morning_filter:
        morning_bars = day_df[day_df["dt"].dt.time < entry_time]
        if not morning_bars.empty:
            m_open = float(morning_bars.iloc[0]["open"])
            m_high = float(morning_bars["high"].max())
            m_low = float(morning_bars["low"].min())
            m_range_pct = ((m_high - m_low) / m_open) * 100.0 if m_open > 0 else 0.0
            if m_range_pct >= morning_filter_threshold_pct:
                return None

    entry_end_t = (datetime.combine(t_date, entry_time) + timedelta(minutes=5)).time()
    entry_start_t = (datetime.combine(t_date, entry_time) - timedelta(minutes=5)).time()
    entry_bars = day_df[(day_df["dt"].dt.time >= entry_time) & (day_df["dt"].dt.time <= entry_end_t)]
    if entry_bars.empty:
        entry_bars = day_df[(day_df["dt"].dt.time >= entry_start_t) & (day_df["dt"].dt.time < entry_time)]
    if entry_bars.empty:
        return None

    entry_bar = entry_bars.iloc[0]
    entry_dt = entry_bar["dt"]
    spot_10am = float(entry_bar["open"])
    iv = _resolve_bar_iv(entry_bar, iv, per_bar_iv)

    target_expiry, is_0dte = get_weekly_expiry_for_date(t_date, expiry_weekday=expiry_weekday)
    entry_dte = compute_fractional_dte(target_expiry, entry_dt)
    ce, pe = _select_entry_legs(
        t_date, spot_10am, entry_dte, iv, r, use_atr_strikes,
        daily_atr, atr_multiplier, target_price, leg_sl_pct,
    )

    intraday_bars = day_df[(day_df["dt"] >= entry_dt) & (day_df["dt"].dt.time <= exit_cutoff_time)]
    rolled_today = False
    roll_gross_pnl = 0.0
    roll_taxes = 0.0
    roll_slippage = 0.0

    if strategy_max_loss is None:
        effective_max_loss: Optional[float] = DEFAULT_PORTFOLIO_MAX_LOSS_RS
    elif strategy_max_loss <= 0:
        effective_max_loss = None
    else:
        effective_max_loss = strategy_max_loss

    for _, bar in intraday_bars.iterrows():
        curr_dt = bar["dt"]
        curr_dte = compute_fractional_dte(target_expiry, curr_dt)
        iv = _resolve_bar_iv(bar, iv, per_bar_iv)
        bar_high = float(bar["high"])
        bar_low = float(bar["low"])
        bar_close = float(bar["close"])

        should_break, single_leg_exited = _apply_portfolio_stop_on_bar(
            ce, pe, bar_close, curr_dte, iv, r, total_qty,
            effective_max_loss, use_leg_sl, trail_opposite_to_cost,
        )
        if should_break:
            break

        if not single_leg_exited:
            for leg in (ce, pe):
                if leg.active and leg.cost_trail_pending and leg.sl_price > leg.entry_price:
                    _, best_spot = leg.worst_best_spot(bar_high, bar_low)
                    if black_76_price(best_spot, leg.strike, curr_dte, iv, r, leg.opt_type) < leg.entry_price:
                        leg.sl_price = leg.entry_price
                        leg.cost_trail_pending = False

            prev_stopped = False
            for leg, other in ((ce, pe), (pe, ce)):
                if not leg.active or prev_stopped:
                    continue
                stopped, rolled_today, rg, rt, rs = _evaluate_leg_on_bar(
                    leg, other, t_date, bar_high, bar_low, bar_close, curr_dte, iv, r,
                    total_qty, slippage, leg_sl_pct, use_leg_sl,
                    trail_opposite_to_cost, roll_untested, rolled_today,
                )
                roll_gross_pnl += rg
                roll_taxes += rt
                roll_slippage += rs
                if stopped:
                    prev_stopped = True

        if not ce.active and not pe.active:
            break

        if (ce.active or pe.active) and effective_max_loss is not None:
            ce_px = black_76_price(bar_close, ce.strike, curr_dte, iv, r, "CE") if ce.active else ce.exit_price
            pe_px = black_76_price(bar_close, pe.strike, curr_dte, iv, r, "PE") if pe.active else pe.exit_price
            if ((ce_px - ce.entry_price) + (pe_px - pe.entry_price)) * total_qty >= effective_max_loss:
                for leg, px in ((ce, ce_px), (pe, pe_px)):
                    if leg.active:
                        leg.active = False
                        leg.exit_price = round(px, 2)
                        leg.exit_reason = "STRATEGY_MAX_LOSS_10K"
                break

        if not ce.active and not pe.active:
            break

    if ce.active or pe.active:
        exit_bar = intraday_bars.iloc[-1] if not intraday_bars.empty else entry_bar
        iv = _resolve_bar_iv(exit_bar, iv, per_bar_iv)
        curr_dte = compute_fractional_dte(target_expiry, exit_bar["dt"])
        for leg in (ce, pe):
            if leg.active:
                leg.exit_price = round(black_76_price(float(exit_bar["close"]), leg.strike, curr_dte, iv, r, leg.opt_type), 2)

    ce_cost = calculate_trade_costs(ce.entry_price, ce.exit_price, total_qty, slippage_per_share=slippage, trade_date=t_date)
    pe_cost = calculate_trade_costs(pe.entry_price, pe.exit_price, total_qty, slippage_per_share=slippage, trade_date=t_date)
    day_gross_pnl = round(ce_cost["gross_pnl"] + pe_cost["gross_pnl"] + roll_gross_pnl, 2)
    day_taxes = round(ce_cost["statutory_taxes"] + pe_cost["statutory_taxes"] + roll_taxes, 2)
    day_slippage = round(ce_cost["total_slippage"] + pe_cost["total_slippage"] + roll_slippage, 2)
    day_net_pnl = round(day_gross_pnl - day_taxes - day_slippage, 2)

    return {
        "date": str(t_date),
        "spot_10am": spot_10am,
        "expiry": str(target_expiry),
        "is_0dte": is_0dte,
        "ce_strike": ce.strike,
        "ce_entry": ce.entry_price,
        "ce_exit": ce.exit_price,
        "ce_reason": ce.exit_reason,
        "ce_pnl": ce_cost["net_pnl"],
        "pe_strike": pe.strike,
        "pe_entry": pe.entry_price,
        "pe_exit": pe.exit_price,
        "pe_reason": pe.exit_reason,
        "pe_pnl": pe_cost["net_pnl"],
        "gross_pnl": day_gross_pnl,
        "taxes": day_taxes,
        "slippage": day_slippage,
        "net_pnl": day_net_pnl,
        "rolled": rolled_today,
    }


def _aggregate_backtest_summary(trade_logs: List[Dict[str, Any]]) -> Dict[str, Any]:
    trades_df = pd.DataFrame(trade_logs)
    if trades_df.empty:
        return _empty_backtest_result()

    total_days = len(trades_df)
    win_days = int((trades_df["net_pnl"] > 0).sum())
    loss_days = int((trades_df["net_pnl"] < 0).sum())
    win_rate = round((win_days / total_days) * 100.0, 1) if total_days else 0.0

    total_gross = round(float(trades_df["gross_pnl"].sum()), 2)
    total_net = round(float(trades_df["net_pnl"].sum()), 2)
    total_taxes = round(float(trades_df["taxes"].sum()), 2)
    total_slip = round(float(trades_df["slippage"].sum()), 2)

    gross_wins = float(trades_df[trades_df["gross_pnl"] > 0]["gross_pnl"].sum())
    gross_losses = abs(float(trades_df[trades_df["gross_pnl"] < 0]["gross_pnl"].sum()))
    profit_factor = round(gross_wins / gross_losses, 2) if gross_losses > 0 else 999.0

    cum_net = pd.concat([pd.Series([0.0]), trades_df["net_pnl"]]).cumsum()
    peak = cum_net.cummax()
    max_dd = round(float((cum_net - peak).min()), 2)

    trades_df["month"] = pd.to_datetime(trades_df["date"]).dt.strftime("%Y-%m")
    monthly_summary = trades_df.groupby("month")["net_pnl"].sum().round(2).reset_index().to_dict(orient="records")

    return {
        "summary": {
            "total_days_traded": total_days,
            "win_days": win_days,
            "loss_days": loss_days,
            "win_rate_pct": win_rate,
            "gross_pnl": total_gross,
            "net_pnl": total_net,
            "total_taxes_and_brokerage": total_taxes,
            "total_slippage": total_slip,
            "profit_factor": profit_factor,
            "max_drawdown": max_dd,
            "avg_daily_net": round(total_net / total_days, 2) if total_days else 0.0,
        },
        "trades": trade_logs,
        "monthly": monthly_summary,
    }


def run_backtest_simulation(
    bars_df: pd.DataFrame,
    slippage: float = 0.50,
    lots: int = 10,
    lot_size: int = 65,
    iv: float = 0.13,
    r: float = 0.065,
    expiry_weekday: int | Callable[[date], int | Tuple[date, bool]] = 1,
    strategy_max_loss: Optional[float] = 0.0,
    use_leg_sl: bool = True,
    leg_sl_pct: float = 0.70,
    trail_opposite_to_cost: bool = False,
    roll_untested: bool = True,
    entry_time: time = time(10, 0),
    exit_cutoff_time: time = time(15, 15),
    morning_filter: bool = False,
    morning_filter_threshold_pct: float = 0.60,
    use_atr_strikes: bool = False,
    atr_multiplier: float = 1.25,
    target_price: float = 30.0,
    per_bar_iv: bool = False,
    skip_event_days: bool = False,
) -> Dict[str, Any]:
    """
    Run day-by-day historical simulation of the 10:00 AM short strangle.
    When `per_bar_iv=True`, reprices every 5m bar using that bar's India VIX (`vix` column).
    """
    df = bars_df.copy()
    if df.empty:
        return _empty_backtest_result()

    if "timestamps" in df.columns:
        df["dt"] = pd.to_datetime(df["timestamps"])
    elif "date" in df.columns:
        df["dt"] = pd.to_datetime(df["date"])
    else:
        df["dt"] = pd.to_datetime(df.index)

    df["trade_date"] = df["dt"].dt.date
    trade_dates = sorted(df["trade_date"].unique())
    total_qty = lots * lot_size
    daily_atr = calculate_daily_atr(df, period=14) if use_atr_strikes else None

    trade_logs: List[Dict[str, Any]] = []
    for t_date in trade_dates:
        if skip_event_days and event_day_name(t_date):
            continue
        day_df = df[df["trade_date"] == t_date].sort_values("dt")
        day_trade = _simulate_single_day(
            t_date=t_date,
            day_df=day_df,
            daily_atr=daily_atr,
            default_iv=iv,
            slippage=slippage,
            total_qty=total_qty,
            r=r,
            expiry_weekday=expiry_weekday,
            strategy_max_loss=strategy_max_loss,
            use_leg_sl=use_leg_sl,
            leg_sl_pct=leg_sl_pct,
            trail_opposite_to_cost=trail_opposite_to_cost,
            roll_untested=roll_untested,
            entry_time=entry_time,
            exit_cutoff_time=exit_cutoff_time,
            morning_filter=morning_filter,
            morning_filter_threshold_pct=morning_filter_threshold_pct,
            use_atr_strikes=use_atr_strikes,
            atr_multiplier=atr_multiplier,
            target_price=target_price,
            per_bar_iv=per_bar_iv,
        )
        if day_trade is not None:
            trade_logs.append(day_trade)

    return _aggregate_backtest_summary(trade_logs)
