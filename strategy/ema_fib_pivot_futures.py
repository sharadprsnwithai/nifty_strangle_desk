"""EMA10 + Fibonacci Pivot intraday backtest engine for Nifty 50 Futures.

Zero-lookahead, bar-by-bar state machine adapted from EMA10_FIB_PIVOT_OPT_V1
to trade Nifty Futures directly (LONG / SHORT) with NSE Futures cost accounting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, time
from typing import Any, Literal

import numpy as np
import pandas as pd

Direction = Literal["LONG", "SHORT"]
EngineState = Literal["FLAT", "PENDING_BREAKOUT", "IN_POSITION", "DONE_FOR_DAY"]

PIVOT_RATIOS: tuple[tuple[str, float], ...] = (
    ("S3", -1.000),
    ("S2", -0.618),
    ("S1", -0.382),
    ("P", 0.000),
    ("R1", 0.382),
    ("R2", 0.618),
    ("R3", 1.000),
)


@dataclass(frozen=True)
class DirectionSpec:
    """Parameterized directional rules to keep LONG and SHORT paths unified."""

    name: Direction
    sign: int  # +1 for LONG, -1 for SHORT

    def is_crossed(self, bar_open: float, bar_close: float, ema: float, level: float) -> bool:
        if self.sign > 0:
            return bar_open <= max(ema, level) and bar_close > ema and bar_close > level
        return bar_open >= min(ema, level) and bar_close < ema and bar_close < level

    def pick_crossed_level(self, matches: list[tuple[str, float]]) -> tuple[str, float]:
        if self.sign > 0:
            return max(matches, key=lambda item: item[1])
        return min(matches, key=lambda item: item[1])

    def pick_next_pivot(
        self,
        levels: tuple[tuple[str, float], ...],
        bar_close: float,
    ) -> tuple[str, float] | None:
        if self.sign > 0:
            above = [item for item in levels if item[1] > bar_close]
            return min(above, key=lambda item: item[1]) if above else None
        below = [item for item in levels if item[1] < bar_close]
        return max(below, key=lambda item: item[1]) if below else None

    def compute_stop_loss(
        self,
        active_pivot: float,
        bar_low: float,
        bar_high: float,
        atr: float,
        atr_buffer: float,
    ) -> float:
        if self.sign > 0:
            return min(active_pivot, bar_low) - atr_buffer * atr
        return max(active_pivot, bar_high) + atr_buffer * atr

    def trigger_price(self, bar_high: float, bar_low: float) -> float:
        return bar_high if self.sign > 0 else bar_low

    def is_triggered(self, bar_high: float, bar_low: float, trigger: float) -> bool:
        return bar_high > trigger if self.sign > 0 else bar_low < trigger

    def is_gap_through_trigger(self, bar_open: float, trigger: float) -> bool:
        return bar_open > trigger if self.sign > 0 else bar_open < trigger

    def is_stop_breached(self, price: float, stop_loss: float) -> bool:
        return price <= stop_loss if self.sign > 0 else price >= stop_loss

    def is_target_hit(self, bar_high: float, bar_low: float, target: float) -> bool:
        return bar_high >= target if self.sign > 0 else bar_low <= target

    def favorable_excursion(self, bar_high: float, bar_low: float, entry_price: float) -> float:
        return (bar_high - entry_price) if self.sign > 0 else (entry_price - bar_low)


DIRECTION_SPECS: tuple[DirectionSpec, ...] = (
    DirectionSpec(name="LONG", sign=1),
    DirectionSpec(name="SHORT", sign=-1),
)
SPEC_BY_NAME: dict[Direction, DirectionSpec] = {spec.name: spec for spec in DIRECTION_SPECS}


@dataclass(frozen=True)
class FuturesBacktestConfig:
    """Configuration for EMA10 + Fibonacci Pivot Nifty Futures backtest."""

    ema_period: int = 10
    adx_period: int = 14
    atr_period: int = 14
    vol_sma_period: int = 20
    adx_threshold: float = 22.0
    vol_multiplier: float = 1.30
    use_volume_gate: bool = True
    min_rr_room_ratio: float = 1.50
    signal_start: str = "09:30"
    signal_end: str = "14:30"
    square_off_time: str = "15:15"
    spot_sl_atr_buffer: float = 0.25
    use_breakeven_trail: bool = True
    breakeven_trigger_r: float = 1.0
    breakeven_cost_buffer_pts: float = 2.0
    use_time_stop: bool = True
    time_stop_bars: int = 6
    time_stop_min_r: float = 0.25
    max_trades_per_day: int = 2
    max_consecutive_losses: int = 2
    daily_max_drawdown_pct: float = 0.02
    risk_per_trade_pct: float = 0.01
    initial_equity: float = 1_000_000.0
    lot_size: int = 75
    fixed_lots: int = 0  # 0 => dynamic 1% equity risk sizing; >0 => fixed lot count
    slippage_pts_per_side: float = 0.75
    brokerage_per_order: float = 20.0
    stt_sell_pct: float = 0.0002
    entry_fill_mode: Literal["trigger", "close"] = "trigger"
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FuturesBacktestConfig:
        known = {f.name for f in cls.__dataclass_fields__.values() if f.name != "extra"}
        kwargs = {k: v for k, v in data.items() if k in known}
        extra = {k: v for k, v in data.items() if k not in known}
        return cls(**kwargs, extra=extra)

    def to_dict(self) -> dict[str, Any]:
        out = {
            f.name: getattr(self, f.name)
            for f in self.__dataclass_fields__.values()
            if f.name != "extra"
        }
        out.update(self.extra)
        return out


@dataclass(frozen=True)
class PivotLevels:
    """Daily Fibonacci pivot levels computed strictly from D-1."""

    day: date
    levels: tuple[tuple[str, float], ...]


@dataclass
class PendingSignal:
    """Signal generated at bar t close, awaiting breakout trigger on bar t+1."""

    direction: Direction
    trigger_price: float
    active_pivot_name: str
    active_pivot: float
    target_pivot_name: str
    target_pivot: float
    signal_bar_idx: int
    signal_low: float
    signal_high: float
    signal_atr: float


@dataclass
class OpenPosition:
    """Active Nifty Futures position state."""

    trade_id: int
    direction: Direction
    entry_bar_idx: int
    entry_time: pd.Timestamp
    raw_entry_price: float
    entry_price: float
    stop_loss: float
    initial_stop_loss: float
    target_pivot: float
    active_pivot_name: str
    target_pivot_name: str
    lots: int
    qty: int
    risk_pts: float
    bars_held: int = 0
    is_breakeven: bool = False


@dataclass(frozen=True)
class BacktestResult:
    """Full backtest output artifacts."""

    trades_df: pd.DataFrame
    equity_curve_df: pd.DataFrame
    summary_metrics: dict[str, Any]


def _parse_hhmm(hhmm: str) -> time:
    parts = hhmm.split(":")
    return time(int(parts[0]), int(parts[1]))


def compute_indicators(df: pd.DataFrame, cfg: FuturesBacktestConfig) -> pd.DataFrame:
    """Compute continuous EMA10, Wilder ATR14, Wilder ADX14, and Volume SMA20."""
    out = df.copy()
    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    vol = out["volume"].astype(float) if "volume" in out.columns else pd.Series(0.0, index=out.index)

    out["ema_10"] = close.ewm(span=cfg.ema_period, adjust=False).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_alpha = 1.0 / float(cfg.atr_period)
    out["atr_14"] = tr.ewm(alpha=atr_alpha, adjust=False).mean()

    up_move = high - high.shift(1)
    down_move = low.shift(1) - low
    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0),
        index=out.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0),
        index=out.index,
    )

    adx_alpha = 1.0 / float(cfg.adx_period)
    atr_adx = tr.ewm(alpha=adx_alpha, adjust=False).mean()
    plus_di = 100.0 * (plus_dm.ewm(alpha=adx_alpha, adjust=False).mean() / atr_adx.replace(0.0, np.nan))
    minus_di = 100.0 * (minus_dm.ewm(alpha=adx_alpha, adjust=False).mean() / atr_adx.replace(0.0, np.nan))
    di_sum = plus_di + minus_di
    dx = 100.0 * ((plus_di - minus_di).abs() / di_sum.replace(0.0, np.nan))
    out["adx_14"] = dx.fillna(0.0).ewm(alpha=adx_alpha, adjust=False).mean()

    out["vol_sma_20"] = vol.rolling(cfg.vol_sma_period, min_periods=cfg.vol_sma_period).mean()
    return out


def compute_daily_pivots(df: pd.DataFrame) -> dict[date, PivotLevels]:
    """Compute Fibonacci pivot levels for day D strictly from completed day D-1."""
    daily = (
        df.assign(_day=df["timestamp"].dt.date)
        .groupby("_day", sort=True)
        .agg(high=("high", "max"), low=("low", "min"), close=("close", "last"))
    )
    pivots: dict[date, PivotLevels] = {}
    days = list(daily.index)
    for idx in range(1, len(days)):
        prev = daily.iloc[idx - 1]
        day_range = float(prev["high"]) - float(prev["low"])
        if day_range <= 0.0:
            continue
        p = (float(prev["high"]) + float(prev["low"]) + float(prev["close"])) / 3.0
        levels = tuple((name, p + ratio * day_range) for name, ratio in PIVOT_RATIOS)
        pivots[days[idx]] = PivotLevels(day=days[idx], levels=levels)
    return pivots


def compute_futures_costs(
    direction: Direction,
    raw_entry: float,
    raw_exit: float,
    entry_price: float,
    exit_price: float,
    qty: int,
    cfg: FuturesBacktestConfig,
) -> dict[str, float]:
    """Compute NSE Futures gross PnL, slippage, statutory charges, and net PnL."""
    spec = SPEC_BY_NAME[direction]
    raw_gross_pnl = spec.sign * (raw_exit - raw_entry) * qty
    gross_after_slip = spec.sign * (exit_price - entry_price) * qty
    slippage_inr = raw_gross_pnl - gross_after_slip

    buy_val = (entry_price if spec.sign > 0 else exit_price) * qty
    sell_val = (exit_price if spec.sign > 0 else entry_price) * qty
    turnover = buy_val + sell_val

    brokerage = 2.0 * cfg.brokerage_per_order
    stt = cfg.stt_sell_pct * sell_val
    exch_fee = 0.00002 * turnover
    sebi_fee = 0.000001 * turnover
    stamp = 0.00002 * buy_val
    gst = 0.18 * (brokerage + exch_fee + sebi_fee)
    statutory_costs = brokerage + stt + exch_fee + sebi_fee + stamp + gst
    total_costs = statutory_costs + slippage_inr
    net_pnl = gross_after_slip - statutory_costs

    return {
        "raw_gross_pnl": round(raw_gross_pnl, 2),
        "gross_pnl": round(gross_after_slip, 2),
        "slippage_inr": round(slippage_inr, 2),
        "statutory_costs": round(statutory_costs, 2),
        "total_costs": round(total_costs, 2),
        "net_pnl": round(net_pnl, 2),
    }


def _normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "timestamp" not in out.columns and "date" in out.columns:
        out = out.rename(columns={"date": "timestamp"})
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    if out["timestamp"].dt.tz is None:
        out["timestamp"] = out["timestamp"].dt.tz_localize("Asia/Kolkata")
    else:
        out["timestamp"] = out["timestamp"].dt.tz_convert("Asia/Kolkata")
    if "volume" not in out.columns:
        out["volume"] = 0.0
    return out.sort_values("timestamp").reset_index(drop=True)


def run_futures_backtest(
    df: pd.DataFrame,
    cfg: FuturesBacktestConfig | None = None,
) -> BacktestResult:
    """Run deterministic bar-by-bar backtest on Nifty 50 5m bars using Futures execution."""
    config = cfg or FuturesBacktestConfig()
    bars = compute_indicators(_normalize_dataframe(df), config)
    pivots_by_day = compute_daily_pivots(bars)

    signal_start_t = _parse_hhmm(config.signal_start)
    signal_end_t = _parse_hhmm(config.signal_end)
    square_off_t = _parse_hhmm(config.square_off_time)

    current_equity = config.initial_equity
    day_start_equity = current_equity
    current_day: date | None = None
    state: EngineState = "FLAT"
    trades_today = 0
    consecutive_losses_today = 0
    pending_signal: PendingSignal | None = None
    position: OpenPosition | None = None
    trade_counter = 0

    trades: list[dict[str, Any]] = []
    daily_equity: list[dict[str, Any]] = []

    def close_position(
        pos: OpenPosition,
        bar_ts: pd.Timestamp,
        raw_exit: float,
        exit_reason: str,
    ) -> None:
        nonlocal current_equity, trades_today, consecutive_losses_today, state, position
        spec = SPEC_BY_NAME[pos.direction]
        fill_exit = raw_exit - spec.sign * config.slippage_pts_per_side
        costs = compute_futures_costs(
            direction=pos.direction,
            raw_entry=pos.raw_entry_price,
            raw_exit=raw_exit,
            entry_price=pos.entry_price,
            exit_price=fill_exit,
            qty=pos.qty,
            cfg=config,
        )
        net_pnl = costs["net_pnl"]
        current_equity += net_pnl
        trades_today += 1
        consecutive_losses_today = (consecutive_losses_today + 1) if net_pnl < 0.0 else 0

        pts_move = spec.sign * (fill_exit - pos.entry_price)
        r_mult = (pts_move / pos.risk_pts) if pos.risk_pts > 0.0 else 0.0
        trades.append(
            {
                "trade_id": pos.trade_id,
                "date": pos.entry_time.date(),
                "entry_time": pos.entry_time,
                "exit_time": bar_ts,
                "direction": pos.direction,
                "active_pivot_name": pos.active_pivot_name,
                "target_pivot_name": pos.target_pivot_name,
                "fut_entry": round(pos.entry_price, 2),
                "fut_exit": round(fill_exit, 2),
                "stop_loss": round(pos.initial_stop_loss, 2),
                "target_pivot": round(pos.target_pivot, 2),
                "risk_pts": round(pos.risk_pts, 2),
                "pts_pnl": round(pts_move, 2),
                "r_multiple": round(r_mult, 3),
                "lots": pos.lots,
                "qty": pos.qty,
                "raw_gross_pnl": costs["raw_gross_pnl"],
                "gross_pnl": costs["gross_pnl"],
                "costs": costs["total_costs"],
                "net_pnl": net_pnl,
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

    for t in range(1, len(bars)):
        ts = timestamps[t]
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

        # Step A: EOD & Daily Drawdown Circuit Breaker
        if bar_time >= square_off_t:
            if state == "IN_POSITION" and position is not None:
                position.bars_held += 1
                close_position(position, ts, s_close, "EOD_SQUARE_OFF")
            pending_signal = None
            state = "DONE_FOR_DAY"
            continue

        if day_start_equity > 0.0 and (day_start_equity - current_equity) / day_start_equity >= config.daily_max_drawdown_pct:
            if state == "IN_POSITION" and position is not None:
                position.bars_held += 1
                close_position(position, ts, s_close, "DAILY_MAX_DD")
            pending_signal = None
            state = "DONE_FOR_DAY"
            continue

        # Step B: Active Position Management
        if state == "IN_POSITION" and position is not None and t > position.entry_bar_idx:
            spec = SPEC_BY_NAME[position.direction]
            position.bars_held += 1

            if spec.is_stop_breached(s_open, position.stop_loss):
                reason = "BREAKEVEN_SL_GAP" if position.is_breakeven else "SPOT_SL_GAP"
                close_position(position, ts, s_open, reason)
                continue

            if spec.is_stop_breached(s_low if spec.sign > 0 else s_high, position.stop_loss):
                reason = "BREAKEVEN_SL" if position.is_breakeven else "SPOT_SL"
                close_position(position, ts, position.stop_loss, reason)
                continue

            if spec.is_target_hit(s_high, s_low, position.target_pivot):
                close_position(position, ts, position.target_pivot, "PIVOT_TP")
                continue

            if config.use_time_stop and position.bars_held >= config.time_stop_bars:
                curr_pts = spec.sign * (s_close - position.entry_price)
                if curr_pts < config.time_stop_min_r * position.risk_pts:
                    close_position(position, ts, s_close, "TIME_STOP")
                    continue

            if (
                config.use_breakeven_trail
                and not position.is_breakeven
                and spec.favorable_excursion(s_high, s_low, position.entry_price)
                >= config.breakeven_trigger_r * position.risk_pts
            ):
                be_level = position.entry_price + spec.sign * config.breakeven_cost_buffer_pts
                if spec.sign > 0:
                    position.stop_loss = max(position.stop_loss, be_level)
                else:
                    position.stop_loss = min(position.stop_loss, be_level)
                position.is_breakeven = True
            continue

        # Step C: Pending Breakout Trigger
        if state == "PENDING_BREAKOUT" and pending_signal is not None:
            sig = pending_signal
            pending_signal = None
            if t == sig.signal_bar_idx + 1 and bar_time <= signal_end_t:
                spec = SPEC_BY_NAME[sig.direction]
                if spec.is_triggered(s_high, s_low, sig.trigger_price):
                    if spec.is_gap_through_trigger(s_open, sig.trigger_price):
                        raw_entry = s_open
                    elif config.entry_fill_mode == "close":
                        raw_entry = s_close
                    else:
                        raw_entry = sig.trigger_price

                    entry_price = raw_entry + spec.sign * config.slippage_pts_per_side
                    stop_loss = spec.compute_stop_loss(
                        sig.active_pivot,
                        sig.signal_low,
                        sig.signal_high,
                        sig.signal_atr,
                        config.spot_sl_atr_buffer,
                    )
                    risk_pts = spec.sign * (entry_price - stop_loss)
                    if risk_pts > 0.0:
                        if config.fixed_lots > 0:
                            lots = config.fixed_lots
                        else:
                            max_risk_inr = current_equity * config.risk_per_trade_pct
                            lots = int(max_risk_inr // (risk_pts * config.lot_size))
                        if lots >= 1:
                            trade_counter += 1
                            position = OpenPosition(
                                trade_id=trade_counter,
                                direction=sig.direction,
                                entry_bar_idx=t,
                                entry_time=ts,
                                raw_entry_price=raw_entry,
                                entry_price=entry_price,
                                stop_loss=stop_loss,
                                initial_stop_loss=stop_loss,
                                target_pivot=sig.target_pivot,
                                active_pivot_name=sig.active_pivot_name,
                                target_pivot_name=sig.target_pivot_name,
                                lots=lots,
                                qty=lots * config.lot_size,
                                risk_pts=risk_pts,
                            )
                            state = "IN_POSITION"
                            continue
            state = "FLAT"

        # Step D: Signal Detection at Bar t Close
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
                    active_val,
                    s_low,
                    s_high,
                    atr_val,
                    config.spot_sl_atr_buffer,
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

    summary = compute_summary_metrics(trades_df, equity_df, config.initial_equity)
    return BacktestResult(trades_df=trades_df, equity_curve_df=equity_df, summary_metrics=summary)


def compute_summary_metrics(
    trades_df: pd.DataFrame,
    equity_df: pd.DataFrame,
    initial_equity: float,
) -> dict[str, Any]:
    """Compute portfolio, trade-level, exit-reason, and pivot-level metrics."""
    if trades_df.empty:
        return {
            "total_trades": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "expectancy_inr": 0.0,
            "expectancy_r": 0.0,
            "net_profit_inr": 0.0,
            "net_return_pct": 0.0,
            "cagr_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "sharpe_ratio": 0.0,
            "total_pts_pnl": 0.0,
            "by_exit_reason": {},
            "by_pivot": {},
            "by_direction": {},
        }

    total_trades = int(len(trades_df))
    wins = trades_df[trades_df["net_pnl"] > 0.0]
    losses = trades_df[trades_df["net_pnl"] <= 0.0]
    win_rate = float(len(wins) / total_trades * 100.0)
    gross_win = float(wins["net_pnl"].sum()) if not wins.empty else 0.0
    gross_loss = float(abs(losses["net_pnl"].sum())) if not losses.empty else 0.0
    profit_factor = (gross_win / gross_loss) if gross_loss > 0.0 else float("inf")

    net_profit = float(trades_df["net_pnl"].sum())
    net_return_pct = net_profit / initial_equity * 100.0
    expectancy_inr = float(trades_df["net_pnl"].mean())
    expectancy_r = float(trades_df["r_multiple"].mean())
    total_pts = float(trades_df["pts_pnl"].sum())

    max_dd_pct = float(equity_df["drawdown_pct"].max()) if not equity_df.empty else 0.0
    sharpe = 0.0
    cagr_pct = 0.0
    if len(equity_df) >= 2:
        daily_ret = equity_df["equity"].pct_change().dropna()
        std = float(daily_ret.std(ddof=1))
        if std > 0.0:
            sharpe = float((daily_ret.mean() / std) * np.sqrt(252.0))
        n_days = max(1, (equity_df["date"].iloc[-1] - equity_df["date"].iloc[0]).days)
        years = n_days / 365.25
        final_eq = float(equity_df["equity"].iloc[-1])
        if years > 0.0 and final_eq > 0.0:
            cagr_pct = float(((final_eq / initial_equity) ** (1.0 / years) - 1.0) * 100.0)

    by_exit = (
        trades_df.groupby("exit_reason")
        .agg(
            trades=("net_pnl", "count"),
            win_rate_pct=("net_pnl", lambda s: round(float((s > 0).mean() * 100.0), 2)),
            net_pnl=("net_pnl", "sum"),
            avg_r=("r_multiple", "mean"),
        )
        .round(2)
        .to_dict(orient="index")
    )

    by_pivot = (
        trades_df.groupby("active_pivot_name")
        .agg(
            trades=("net_pnl", "count"),
            win_rate_pct=("net_pnl", lambda s: round(float((s > 0).mean() * 100.0), 2)),
            net_pnl=("net_pnl", "sum"),
            avg_r=("r_multiple", "mean"),
        )
        .round(2)
        .to_dict(orient="index")
    )

    by_direction = (
        trades_df.groupby("direction")
        .agg(
            trades=("net_pnl", "count"),
            win_rate_pct=("net_pnl", lambda s: round(float((s > 0).mean() * 100.0), 2)),
            net_pnl=("net_pnl", "sum"),
            avg_r=("r_multiple", "mean"),
        )
        .round(2)
        .to_dict(orient="index")
    )

    return {
        "total_trades": total_trades,
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(profit_factor, 3),
        "expectancy_inr": round(expectancy_inr, 2),
        "expectancy_r": round(expectancy_r, 3),
        "net_profit_inr": round(net_profit, 2),
        "net_return_pct": round(net_return_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "sharpe_ratio": round(sharpe, 3),
        "total_pts_pnl": round(total_pts, 2),
        "by_exit_reason": by_exit,
        "by_pivot": by_pivot,
        "by_direction": by_direction,
    }
