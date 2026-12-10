"""EMA10 + Fibonacci Pivot synthetic options-buying backtest for Nifty & Sensex."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Any, Literal

import numpy as np
import pandas as pd

from strategy.ema_fib_pivot_futures import (
    DIRECTION_SPECS,
    SPEC_BY_NAME,
    Direction,
    EngineState,
    FuturesBacktestConfig,
    PendingSignal,
    _normalize_dataframe,
    _parse_hhmm,
    compute_daily_pivots,
    compute_indicators,
    compute_summary_metrics,
)
from strategy.options_model import black_76_price, compute_fractional_dte


@dataclass(frozen=True)
class OptionsBacktestConfig:
    """Configuration for EMA10_FIB_PIVOT_OPT_V1 synthetic options backtest."""

    ema_period: int = 10
    adx_period: int = 14
    atr_period: int = 14
    vol_sma_period: int = 20
    adx_threshold: float = 22.0
    vol_multiplier: float = 1.30
    use_volume_gate: bool = False
    min_rr_room_ratio: float = 1.50
    signal_start: str = "09:30"
    signal_end: str = "14:30"
    square_off_time: str = "15:15"
    expiry_rollover_time: str = "13:00"
    expiry_weekday: int = 3  # 3=Thursday (Nifty), 4=Friday (Sensex)
    strike_step: int = 50
    strike_mode: Literal["ITM_1", "ATM"] = "ITM_1"
    spot_sl_atr_buffer: float = 0.25
    opt_hard_sl_pct: float = 0.25
    opt_tp_pct: float = 0.50
    opt_breakeven_trigger_pct: float = 0.25
    use_breakeven_trail: bool = True
    use_time_stop: bool = True
    time_stop_bars: int = 6
    time_stop_min_gain_pct: float = 0.15
    max_trades_per_day: int = 2
    max_consecutive_losses: int = 2
    daily_max_drawdown_pct: float = 0.02
    initial_equity: float = 1_000_000.0
    lot_size: int = 75
    fixed_lots: int = 10
    slippage_per_unit: float = 0.75
    brokerage_per_order: float = 20.0
    stt_sell_pct: float = 0.001
    txn_gst_stamp_pct: float = 0.0006
    default_iv: float = 0.14
    risk_free_rate: float = 0.065
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class OpenOptionPosition:
    """Active synthetic option position."""

    trade_id: int
    direction: Direction
    opt_type: Literal["CE", "PE"]
    strike: int
    expiry: date
    entry_bar_idx: int
    entry_time: pd.Timestamp
    spot_entry: float
    entry_price: float
    opt_sl: float
    opt_tp: float
    spot_sl: float
    target_pivot: float
    active_pivot_name: str
    lots: int
    qty: int
    bars_held: int = 0
    is_breakeven: bool = False


def _resolve_weekly_expiry(current_dt: datetime, expiry_weekday: int, rollover_t: time) -> date:
    days_ahead = (expiry_weekday - current_dt.weekday()) % 7
    candidate = current_dt.date() + timedelta(days=days_ahead)
    if days_ahead == 0 and current_dt.time() >= rollover_t:
        candidate = candidate + timedelta(days=7)
    return candidate


def _compute_realized_iv_series(df: pd.DataFrame, default_iv: float) -> pd.Series:
    """Compute 20-day annualized realized volatility if VIX is not provided."""
    if "vix" in df.columns and df["vix"].notna().any():
        return (df["vix"].astype(float) / 100.0).ffill().fillna(default_iv).clip(0.08, 0.60)
    daily_close = df.assign(_day=df["timestamp"].dt.date).groupby("_day")["close"].last()
    daily_ret = np.log(daily_close / daily_close.shift(1))
    rv_20 = (daily_ret.rolling(20, min_periods=5).std() * np.sqrt(252.0)).shift(1)
    day_to_iv = rv_20.fillna(default_iv).clip(0.08, 0.60).to_dict()
    return df["timestamp"].dt.date.map(day_to_iv).astype(float)


def _synth_ohlc(
    s_open: float,
    s_high: float,
    s_low: float,
    s_close: float,
    strike: int,
    expiry: date,
    ts_naive: datetime,
    iv: float,
    r: float,
    opt_type: Literal["CE", "PE"],
) -> tuple[float, float, float, float]:
    dte = compute_fractional_dte(expiry, ts_naive)
    o_open = black_76_price(s_open, float(strike), dte, iv=iv, r=r, opt_type=opt_type)
    o_close = black_76_price(s_close, float(strike), dte, iv=iv, r=r, opt_type=opt_type)
    o_at_high = black_76_price(s_high, float(strike), dte, iv=iv, r=r, opt_type=opt_type)
    o_at_low = black_76_price(s_low, float(strike), dte, iv=iv, r=r, opt_type=opt_type)
    o_high = max(o_open, o_close, o_at_high, o_at_low)
    o_low = min(o_open, o_close, o_at_high, o_at_low)
    return o_open, o_high, o_low, o_close


def run_options_backtest(
    df: pd.DataFrame,
    cfg: OptionsBacktestConfig | None = None,
) -> dict[str, Any]:
    """Run EMA10_FIB_PIVOT_OPT_V1 using Black-76 synthetic option pricing."""
    config = cfg or OptionsBacktestConfig()
    norm_df = _normalize_dataframe(df)
    ind_cfg = FuturesBacktestConfig(
        ema_period=config.ema_period,
        adx_period=config.adx_period,
        atr_period=config.atr_period,
        vol_sma_period=config.vol_sma_period,
    )
    bars = compute_indicators(norm_df, ind_cfg)
    bars["_iv"] = _compute_realized_iv_series(bars, config.default_iv)
    pivots_by_day = compute_daily_pivots(bars)

    signal_start_t = _parse_hhmm(config.signal_start)
    signal_end_t = _parse_hhmm(config.signal_end)
    square_off_t = _parse_hhmm(config.square_off_time)
    rollover_t = _parse_hhmm(config.expiry_rollover_time)

    current_equity = config.initial_equity
    day_start_equity = current_equity
    current_day: date | None = None
    state: EngineState = "FLAT"
    trades_today = 0
    consecutive_losses_today = 0
    pending_signal: PendingSignal | None = None
    position: OpenOptionPosition | None = None
    trade_counter = 0

    trades: list[dict[str, Any]] = []
    daily_equity: list[dict[str, Any]] = []

    def close_position(
        pos: OpenOptionPosition,
        bar_ts: pd.Timestamp,
        spot_exit: float,
        raw_exit_price: float,
        exit_reason: str,
    ) -> None:
        nonlocal current_equity, trades_today, consecutive_losses_today, state, position
        fill_exit = max(0.05, raw_exit_price - config.slippage_per_unit)
        gross_pnl = (fill_exit - pos.entry_price) * pos.qty
        turnover_buy = pos.entry_price * pos.qty
        turnover_sell = fill_exit * pos.qty
        costs = (
            (2.0 * config.brokerage_per_order)
            + (turnover_sell * config.stt_sell_pct)
            + ((turnover_buy + turnover_sell) * config.txn_gst_stamp_pct)
        )
        net_pnl = round(gross_pnl - costs, 2)
        current_equity += net_pnl
        trades_today += 1
        consecutive_losses_today = (consecutive_losses_today + 1) if net_pnl < 0.0 else 0

        risk_inr = max(1.0, (pos.entry_price - pos.entry_price * (1.0 - config.opt_hard_sl_pct)) * pos.qty)
        r_mult = net_pnl / risk_inr
        trades.append(
            {
                "trade_id": pos.trade_id,
                "date": pos.entry_time.date(),
                "entry_time": pos.entry_time,
                "exit_time": bar_ts,
                "direction": pos.opt_type,
                "strike": pos.strike,
                "expiry": pos.expiry,
                "active_pivot_name": pos.active_pivot_name,
                "spot_entry": round(pos.spot_entry, 2),
                "spot_exit": round(spot_exit, 2),
                "opt_entry": round(pos.entry_price, 2),
                "opt_exit": round(fill_exit, 2),
                "lots": pos.lots,
                "qty": pos.qty,
                "gross_pnl": round(gross_pnl, 2),
                "costs": round(costs, 2),
                "net_pnl": net_pnl,
                "r_multiple": round(r_mult, 3),
                "pts_pnl": round(fill_exit - pos.entry_price, 2),
                "bars_held": pos.bars_held,
                "exit_reason": exit_reason,
            }
        )
        position = None
        if (
            trades_today >= config.max_trades_per_day
            or consecutive_losses_today >= config.max_consecutive_losses
        ):
            state = "DONE_FOR_DAY"
        else:
            state = "FLAT"

    timestamps = bars["timestamp"].tolist()
    opens = bars["open"].to_numpy(dtype=float)
    highs = bars["high"].to_numpy(dtype=float)
    lows = bars["low"].to_numpy(dtype=float)
    closes = bars["close"].to_numpy(dtype=float)
    volumes = bars["volume"].to_numpy(dtype=float)
    emas = bars["ema_10"].to_numpy(dtype=float)
    atrs = bars["atr_14"].to_numpy(dtype=float)
    adxs = bars["adx_14"].to_numpy(dtype=float)
    vol_smas = bars["vol_sma_20"].to_numpy(dtype=float)
    ivs = bars["_iv"].to_numpy(dtype=float)

    for t in range(1, len(bars)):
        ts = timestamps[t]
        ts_naive = ts.to_pydatetime().replace(tzinfo=None)
        bar_day = ts.date()
        bar_time = ts.time()

        if current_day != bar_day:
            if current_day is not None:
                daily_equity.append({"date": current_day, "equity": round(current_equity, 2)})
            current_day = bar_day
            state = "FLAT"
            trades_today = 0
            consecutive_losses_today = 0
            day_start_equity = current_equity
            pending_signal = None
            position = None

        day_pivots = pivots_by_day.get(bar_day)
        if day_pivots is None:
            continue

        s_open, s_high, s_low, s_close = opens[t], highs[t], lows[t], closes[t]
        iv = float(ivs[t])

        # Step A: EOD & Daily DD
        if bar_time >= square_off_t:
            if state == "IN_POSITION" and position is not None:
                position.bars_held += 1
                _, _, _, o_close = _synth_ohlc(
                    s_open, s_high, s_low, s_close, position.strike, position.expiry, ts_naive, iv, config.risk_free_rate, position.opt_type
                )
                close_position(position, ts, s_close, o_close, "EOD_SQUARE_OFF")
            pending_signal = None
            state = "DONE_FOR_DAY"
            continue

        if day_start_equity > 0.0 and (day_start_equity - current_equity) / day_start_equity >= config.daily_max_drawdown_pct:
            if state == "IN_POSITION" and position is not None:
                position.bars_held += 1
                _, _, _, o_close = _synth_ohlc(
                    s_open, s_high, s_low, s_close, position.strike, position.expiry, ts_naive, iv, config.risk_free_rate, position.opt_type
                )
                close_position(position, ts, s_close, o_close, "DAILY_MAX_DD")
            pending_signal = None
            state = "DONE_FOR_DAY"
            continue

        # Step B: Active Position Management
        if state == "IN_POSITION" and position is not None and t > position.entry_bar_idx:
            position.bars_held += 1
            o_open, o_high, o_low, o_close = _synth_ohlc(
                s_open, s_high, s_low, s_close, position.strike, position.expiry, ts_naive, iv, config.risk_free_rate, position.opt_type
            )
            spec = SPEC_BY_NAME[position.direction]

            if spec.is_stop_breached(s_open, position.spot_sl):
                close_position(position, ts, s_open, o_open, "SPOT_SL_GAP")
                continue
            if o_open <= position.opt_sl:
                close_position(position, ts, s_open, o_open, "OPT_SL_GAP")
                continue

            if spec.is_stop_breached(s_low if spec.sign > 0 else s_high, position.spot_sl):
                close_position(position, ts, s_close, o_close, "SPOT_SL")
                continue
            if o_low <= position.opt_sl:
                reason = "BREAKEVEN_SL" if position.is_breakeven else "OPT_SL"
                close_position(position, ts, s_close, position.opt_sl, reason)
                continue

            if o_high >= position.opt_tp:
                close_position(position, ts, s_close, position.opt_tp, "OPT_TP")
                continue
            if spec.is_target_hit(s_high, s_low, position.target_pivot):
                close_position(position, ts, s_close, o_close, "PIVOT_TP")
                continue

            if config.use_time_stop and position.bars_held >= config.time_stop_bars:
                gain_pct = (o_close - position.entry_price) / position.entry_price
                if gain_pct < config.time_stop_min_gain_pct:
                    close_position(position, ts, s_close, o_close, "TIME_STOP")
                    continue

            if (
                config.use_breakeven_trail
                and not position.is_breakeven
                and o_high >= position.entry_price * (1.0 + config.opt_breakeven_trigger_pct)
            ):
                position.opt_sl = max(position.opt_sl, position.entry_price + 2.0)
                position.is_breakeven = True
            continue

        # Step C: Pending Breakout Trigger
        if state == "PENDING_BREAKOUT" and pending_signal is not None:
            sig = pending_signal
            pending_signal = None
            if t == sig.signal_bar_idx + 1 and bar_time <= signal_end_t:
                spec = SPEC_BY_NAME[sig.direction]
                if spec.is_triggered(s_high, s_low, sig.trigger_price):
                    opt_type: Literal["CE", "PE"] = "CE" if sig.direction == "LONG" else "PE"
                    atm_strike = int(round(sig.trigger_price / config.strike_step) * config.strike_step)
                    if config.strike_mode == "ITM_1":
                        strike = atm_strike - config.strike_step if opt_type == "CE" else atm_strike + config.strike_step
                    else:
                        strike = atm_strike
                    expiry = _resolve_weekly_expiry(ts_naive, config.expiry_weekday, rollover_t)
                    o_open, _, _, o_close = _synth_ohlc(
                        s_open, s_high, s_low, s_close, strike, expiry, ts_naive, iv, config.risk_free_rate, opt_type
                    )
                    raw_entry = o_open if spec.is_gap_through_trigger(s_open, sig.trigger_price) else o_close
                    entry_price = raw_entry + config.slippage_per_unit
                    if entry_price > 5.0:
                        opt_sl = round(entry_price * (1.0 - config.opt_hard_sl_pct), 2)
                        opt_tp = round(entry_price * (1.0 + config.opt_tp_pct), 2)
                        spot_sl = spec.compute_stop_loss(
                            sig.active_pivot,
                            sig.signal_low,
                            sig.signal_high,
                            sig.signal_atr,
                            config.spot_sl_atr_buffer,
                        )
                        trade_counter += 1
                        position = OpenOptionPosition(
                            trade_id=trade_counter,
                            direction=sig.direction,
                            opt_type=opt_type,
                            strike=strike,
                            expiry=expiry,
                            entry_bar_idx=t,
                            entry_time=ts,
                            spot_entry=s_open if spec.is_gap_through_trigger(s_open, sig.trigger_price) else s_close,
                            entry_price=entry_price,
                            opt_sl=opt_sl,
                            opt_tp=opt_tp,
                            spot_sl=spot_sl,
                            target_pivot=sig.target_pivot,
                            active_pivot_name=sig.active_pivot_name,
                            lots=config.fixed_lots,
                            qty=config.fixed_lots * config.lot_size,
                        )
                        state = "IN_POSITION"
                        continue
            state = "FLAT"

        # Step D: Signal Detection
        if state == "FLAT" and signal_start_t <= bar_time <= signal_end_t:
            ema_val = emas[t]
            adx_val = adxs[t]
            adx_prev = adxs[t - 1]
            atr_val = atrs[t]
            vol_val = volumes[t]
            vol_avg = vol_smas[t]
            if np.isnan(adx_val) or np.isnan(adx_prev) or np.isnan(atr_val) or atr_val <= 0.0:
                continue
            if not (adx_val > config.adx_threshold and adx_val > adx_prev):
                continue
            if config.use_volume_gate:
                if np.isnan(vol_avg) or vol_avg <= 0.0 or vol_val < config.vol_multiplier * vol_avg:
                    continue

            candidates: list[PendingSignal] = []
            for spec in DIRECTION_SPECS:
                matches = [
                    lvl for lvl in day_pivots.levels if spec.is_crossed(s_open, s_close, ema_val, lvl[1])
                ]
                if not matches:
                    continue
                active_name, active_val = spec.pick_crossed_level(matches)
                next_lvl = spec.pick_next_pivot(day_pivots.levels, s_close)
                if next_lvl is None:
                    continue
                target_name, target_val = next_lvl
                sl_cand = spec.compute_stop_loss(
                    active_val, s_low, s_high, atr_val, config.spot_sl_atr_buffer
                )
                trig = spec.trigger_price(s_high, s_low)
                spot_risk = spec.sign * (trig - sl_cand)
                spot_reward = spec.sign * (target_val - trig)
                if spot_risk > 0.0 and spot_reward >= config.min_rr_room_ratio * spot_risk:
                    candidates.append(
                        PendingSignal(
                            direction=spec.name,
                            trigger_price=trig,
                            active_pivot_name=active_name,
                            active_pivot=active_val,
                            target_pivot_name=target_name,
                            target_pivot=target_val,
                            signal_bar_idx=t,
                            signal_low=s_low,
                            signal_high=s_high,
                            signal_atr=atr_val,
                        )
                    )
            if len(candidates) == 1:
                pending_signal = candidates[0]
                state = "PENDING_BREAKOUT"

    if current_day is not None:
        daily_equity.append({"date": current_day, "equity": round(current_equity, 2)})

    trades_df = pd.DataFrame(trades)
    equity_df = pd.DataFrame(daily_equity)
    if not equity_df.empty:
        equity_df["peak_equity"] = equity_df["equity"].cummax()
        equity_df["drawdown_pct"] = (
            (equity_df["peak_equity"] - equity_df["equity"]) / equity_df["peak_equity"] * 100.0
        )
    return {
        "trades_df": trades_df,
        "equity_curve_df": equity_df,
        "summary_metrics": compute_summary_metrics(trades_df, equity_df, config.initial_equity),
    }
