"""10:15 1H Roof & Floor Reversal Strategy (STRAT_1015_1H_ROOF_FLOOR_REV_V1).

Pure, deterministic state-machine engine operating on 5-minute OHLC bars.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from enum import Enum
from typing import Any, Literal, Mapping, Sequence


Side = Literal["SHORT", "LONG"]
ExitReason = Literal["SL", "TARGET", "EOD_SQUAREOFF", "MARK_TO_MARKET"]


class StrategyState(str, Enum):
    """Deterministic intraday states for STRAT_1015_1H_ROOF_FLOOR_REV_V1."""

    WAIT_FOR_1015 = "WAIT_FOR_1015"
    SCAN_ZONES = "SCAN_ZONES"
    ROOF_SIGNAL_PENDING = "ROOF_SIGNAL_PENDING"
    FLOOR_SIGNAL_PENDING = "FLOOR_SIGNAL_PENDING"
    IN_SHORT = "IN_SHORT"
    IN_LONG = "IN_LONG"
    SESSION_DONE = "SESSION_DONE"
    SESSION_ABORTED = "SESSION_ABORTED"


@dataclass(frozen=True)
class RoofFloorConfig:
    """Configuration constants for the 10:15 1H Roof & Floor Reversal strategy."""

    max_wick_pct: float = 0.35
    wick_line_buffer_ticks: int = 2
    tick_size: float = 0.05
    min_signal_body_ratio: float = 0.60
    doji_max_body_ratio: float = 0.15
    sl_buffer_points: float = 2.0
    rr_ratio: float = 2.0
    max_trades_per_day: int = 2
    one_trade_per_zone: bool = True
    entry_cutoff_time: time = time(14, 45, 0)
    eod_squareoff_time: time = time(15, 15, 0)
    anchor_start_time: time = time(9, 15, 0)
    anchor_end_time: time = time(10, 15, 0)
    rolling_anchor: bool = False
    rolling_anchor_end_time: time = time(14, 15, 0)
    bar_minutes: int = 5
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RoofFloorConfig:
        """Construct config from a mapping while preserving unknown keys."""
        known_keys = {
            "max_wick_pct",
            "wick_line_buffer_ticks",
            "tick_size",
            "min_signal_body_ratio",
            "doji_max_body_ratio",
            "sl_buffer_points",
            "rr_ratio",
            "max_trades_per_day",
            "one_trade_per_zone",
            "entry_cutoff_time",
            "eod_squareoff_time",
            "anchor_start_time",
            "anchor_end_time",
            "rolling_anchor",
            "rolling_anchor_end_time",
            "bar_minutes",
        }
        extra = {k: v for k, v in data.items() if k not in known_keys}
        return cls(
            max_wick_pct=float(data.get("max_wick_pct", 0.35)),
            wick_line_buffer_ticks=int(data.get("wick_line_buffer_ticks", 2)),
            tick_size=float(data.get("tick_size", 0.05)),
            min_signal_body_ratio=float(data.get("min_signal_body_ratio", 0.60)),
            doji_max_body_ratio=float(data.get("doji_max_body_ratio", 0.15)),
            sl_buffer_points=float(data.get("sl_buffer_points", 2.0)),
            rr_ratio=float(data.get("rr_ratio", 2.0)),
            max_trades_per_day=int(data.get("max_trades_per_day", 2)),
            one_trade_per_zone=bool(data.get("one_trade_per_zone", True)),
            entry_cutoff_time=_parse_time(data.get("entry_cutoff_time"), time(14, 45, 0)),
            eod_squareoff_time=_parse_time(data.get("eod_squareoff_time"), time(15, 15, 0)),
            anchor_start_time=_parse_time(data.get("anchor_start_time"), time(9, 15, 0)),
            anchor_end_time=_parse_time(data.get("anchor_end_time"), time(10, 15, 0)),
            rolling_anchor=bool(data.get("rolling_anchor", False)),
            rolling_anchor_end_time=_parse_time(
                data.get("rolling_anchor_end_time"), time(14, 15, 0)
            ),
            bar_minutes=int(data.get("bar_minutes", 5)),
            extra=extra,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize config back to a plain dictionary including extra keys."""
        out: dict[str, Any] = dict(self.extra)
        out.update(
            {
                "max_wick_pct": self.max_wick_pct,
                "wick_line_buffer_ticks": self.wick_line_buffer_ticks,
                "tick_size": self.tick_size,
                "min_signal_body_ratio": self.min_signal_body_ratio,
                "doji_max_body_ratio": self.doji_max_body_ratio,
                "sl_buffer_points": self.sl_buffer_points,
                "rr_ratio": self.rr_ratio,
                "max_trades_per_day": self.max_trades_per_day,
                "one_trade_per_zone": self.one_trade_per_zone,
                "entry_cutoff_time": self.entry_cutoff_time.strftime("%H:%M:%S"),
                "eod_squareoff_time": self.eod_squareoff_time.strftime("%H:%M:%S"),
                "anchor_start_time": self.anchor_start_time.strftime("%H:%M:%S"),
                "anchor_end_time": self.anchor_end_time.strftime("%H:%M:%S"),
                "rolling_anchor": self.rolling_anchor,
                "rolling_anchor_end_time": self.rolling_anchor_end_time.strftime("%H:%M:%S"),
                "bar_minutes": self.bar_minutes,
            }
        )
        return out


def _parse_time(value: Any, default: time) -> time:
    if value is None:
        return default
    if isinstance(value, time):
        return value
    if isinstance(value, str):
        return time.fromisoformat(value)
    raise TypeError(f"Expected time or ISO string, got {type(value).__name__}")


@dataclass(frozen=True)
class Candle:
    """OHLC bar with bar start timestamp."""

    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0

    @property
    def bar_range(self) -> float:
        return self.high - self.low

    @property
    def body(self) -> float:
        return abs(self.close - self.open)

    @property
    def body_ratio(self) -> float:
        rng = self.bar_range
        if rng <= 0.0:
            return 0.0
        return self.body / rng

    def close_time(self, bar_minutes: int = 5) -> time:
        """Return wall-clock close time of this bar."""
        return (self.timestamp + timedelta(minutes=bar_minutes)).time()


@dataclass(frozen=True)
class Zones:
    """Constructed 10:15 1H Roof and Floor zones."""

    anchor: Candle
    roof_high: float
    roof_low: float
    floor_high: float
    floor_low: float
    roof_collapsed: bool
    floor_collapsed: bool


@dataclass(frozen=True)
class ActivePosition:
    """Open intraday trade state."""

    side: Side
    zone: Literal["ROOF", "FLOOR"]
    signal_time: datetime
    entry_time: datetime
    entry_price: float
    sl: float
    target: float
    risk: float


@dataclass(frozen=True)
class TradeRecord:
    """Completed trade record."""

    symbol: str
    session_date: date
    side: Side
    zone: Literal["ROOF", "FLOOR"]
    signal_time: datetime
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    sl: float
    target: float
    exit_price: float
    exit_reason: ExitReason
    risk_points: float
    pnl_points: float
    r_multiple: float


@dataclass(frozen=True)
class DayResult:
    """Per-session execution outcome."""

    symbol: str
    session_date: date
    terminal_state: StrategyState
    zones: Zones | None
    trades: tuple[TradeRecord, ...]


@dataclass(frozen=True)
class BacktestSummary:
    """Aggregated backtest statistics for one instrument."""

    symbol: str
    start_date: date | None
    end_date: date | None
    trading_days: int
    aborted_days: int
    total_trades: int
    wins: int
    losses: int
    eod_exits: int
    win_rate_pct: float
    total_pnl_points: float
    total_r: float
    avg_r: float
    profit_factor: float
    max_drawdown_points: float
    max_drawdown_r: float
    trades: tuple[TradeRecord, ...]
    days: tuple[DayResult, ...]


def is_doji(candle: Candle, cfg: RoofFloorConfig) -> bool:
    """Return True when candle lacks qualifying directional body."""
    return candle.body_ratio <= cfg.doji_max_body_ratio


def is_strong_red(candle: Candle, cfg: RoofFloorConfig) -> bool:
    """Return True for a strong bearish signal candle."""
    return (
        candle.close < candle.open
        and candle.body_ratio >= cfg.min_signal_body_ratio
        and not is_doji(candle, cfg)
    )


def is_strong_green(candle: Candle, cfg: RoofFloorConfig) -> bool:
    """Return True for a strong bullish signal candle."""
    return (
        candle.close > candle.open
        and candle.body_ratio >= cfg.min_signal_body_ratio
        and not is_doji(candle, cfg)
    )


def touches_roof(candle: Candle, zones: Zones) -> bool:
    """Return True if candle high reaches into or above Roof zone."""
    return candle.high >= zones.roof_low


def touches_floor(candle: Candle, zones: Zones) -> bool:
    """Return True if candle low reaches into or below Floor zone."""
    return candle.low <= zones.floor_high


def build_anchor_candle(
    bars: Sequence[Candle],
    cfg: RoofFloorConfig,
    window_start: time | None = None,
    window_end: time | None = None,
) -> Candle | None:
    """Aggregate 5m bars in [window_start, window_end) into a 1H anchor candle."""
    start_t = window_start or cfg.anchor_start_time
    end_t = window_end or cfg.anchor_end_time
    anchor_bars = [
        b
        for b in bars
        if start_t <= b.timestamp.time() < end_t
    ]
    if not anchor_bars:
        return None
    return Candle(
        timestamp=anchor_bars[0].timestamp,
        open=anchor_bars[0].open,
        high=max(b.high for b in anchor_bars),
        low=min(b.low for b in anchor_bars),
        close=anchor_bars[-1].close,
        volume=sum(b.volume for b in anchor_bars),
    )


def construct_zones(anchor: Candle, cfg: RoofFloorConfig) -> Zones | None:
    """Construct Roof and Floor zones from the 10:15 1H anchor candle.

    Returns None when the anchor candle has zero range or fails the
    indecision filter (BodyRatio <= DOJI_MAX_BODY_RATIO).
    """
    rng = anchor.bar_range
    if rng <= 0.0 or is_doji(anchor, cfg):
        return None

    upper_wick = anchor.high - max(anchor.open, anchor.close)
    lower_wick = min(anchor.open, anchor.close) - anchor.low
    tick_band = cfg.wick_line_buffer_ticks * cfg.tick_size

    roof_collapsed = (upper_wick / rng) > cfg.max_wick_pct
    if roof_collapsed:
        roof_high = anchor.high
        roof_low = anchor.high - tick_band
    else:
        roof_high = anchor.high
        roof_low = max(anchor.open, anchor.close)

    floor_collapsed = (lower_wick / rng) > cfg.max_wick_pct
    if floor_collapsed:
        floor_high = anchor.low + tick_band
        floor_low = anchor.low
    else:
        floor_high = min(anchor.open, anchor.close)
        floor_low = anchor.low

    return Zones(
        anchor=anchor,
        roof_high=roof_high,
        roof_low=roof_low,
        floor_high=floor_high,
        floor_low=floor_low,
        roof_collapsed=roof_collapsed,
        floor_collapsed=floor_collapsed,
    )


def _try_enter_from_pending(
    side: Side,
    signal_candle: Candle,
    confirm_candle: Candle,
    zones: Zones,
    cfg: RoofFloorConfig,
) -> ActivePosition | None:
    """Validate confirmation bar and build an ActivePosition if valid."""
    if is_doji(confirm_candle, cfg):
        return None

    entry = confirm_candle.close
    if side == "SHORT":
        if confirm_candle.close >= signal_candle.low:
            return None
        sl = zones.roof_high + cfg.sl_buffer_points
        risk = sl - entry
        if risk <= 0.0:
            return None
        target = entry - cfg.rr_ratio * risk
        zone_name: Literal["ROOF", "FLOOR"] = "ROOF"
    else:
        if confirm_candle.close <= signal_candle.high:
            return None
        sl = zones.floor_low - cfg.sl_buffer_points
        risk = entry - sl
        if risk <= 0.0:
            return None
        target = entry + cfg.rr_ratio * risk
        zone_name = "FLOOR"

    return ActivePosition(
        side=side,
        zone=zone_name,
        signal_time=signal_candle.timestamp,
        entry_time=confirm_candle.timestamp + timedelta(minutes=cfg.bar_minutes),
        entry_price=entry,
        sl=sl,
        target=target,
        risk=risk,
    )


def _check_active_exit(
    pos: ActivePosition,
    bar: Candle,
    cfg: RoofFloorConfig,
) -> tuple[float, ExitReason] | None:
    """Check SL, Target, and EOD exit conditions on a 5m bar.

    Conservative conflict resolution: if both SL and Target fall inside
    the same 5m bar, SL is assumed hit first.
    """
    if pos.side == "SHORT":
        if bar.high >= pos.sl:
            return pos.sl, "SL"
        if bar.low <= pos.target:
            return pos.target, "TARGET"
    else:
        if bar.low <= pos.sl:
            return pos.sl, "SL"
        if bar.high >= pos.target:
            return pos.target, "TARGET"

    if bar.close_time(cfg.bar_minutes) >= cfg.eod_squareoff_time:
        return bar.close, "EOD_SQUAREOFF"
    return None


def _build_trade_record(
    symbol: str,
    session_date: date,
    pos: ActivePosition,
    exit_time: datetime,
    exit_price: float,
    exit_reason: ExitReason,
) -> TradeRecord:
    pnl = (
        pos.entry_price - exit_price
        if pos.side == "SHORT"
        else exit_price - pos.entry_price
    )
    r_mult = pnl / pos.risk if pos.risk > 0.0 else 0.0
    return TradeRecord(
        symbol=symbol,
        session_date=session_date,
        side=pos.side,
        zone=pos.zone,
        signal_time=pos.signal_time,
        entry_time=pos.entry_time,
        exit_time=exit_time,
        entry_price=pos.entry_price,
        sl=pos.sl,
        target=pos.target,
        exit_price=exit_price,
        exit_reason=exit_reason,
        risk_points=pos.risk,
        pnl_points=pnl,
        r_multiple=r_mult,
    )


def _build_zones_for_window(
    bars: Sequence[Candle],
    window_start: time,
    window_end: time,
    cfg: RoofFloorConfig,
) -> Zones | None:
    anchor = build_anchor_candle(bars, cfg, window_start=window_start, window_end=window_end)
    if anchor is None:
        return None
    return construct_zones(anchor, cfg)


def _rolling_anchor_times(cfg: RoofFloorConfig) -> set[time]:
    """Return hourly anchor-roll timestamps strictly after initial anchor up to rolling_anchor_end_time."""
    if not cfg.rolling_anchor:
        return set()
    base = datetime.combine(date(2000, 1, 1), cfg.anchor_end_time)
    end_dt = datetime.combine(date(2000, 1, 1), cfg.rolling_anchor_end_time)
    times: set[time] = set()
    cur = base + timedelta(hours=1)
    while cur <= end_dt:
        times.add(cur.time())
        cur += timedelta(hours=1)
    return times


def run_session(
    symbol: str,
    session_date: date,
    bars: Sequence[Candle],
    cfg: RoofFloorConfig | None = None,
) -> DayResult:
    """Execute the deterministic state machine for a single trading session."""
    config = cfg or RoofFloorConfig()
    sorted_bars = sorted(bars, key=lambda b: b.timestamp)
    zones = _build_zones_for_window(
        sorted_bars, config.anchor_start_time, config.anchor_end_time, config
    )
    if zones is None and not config.rolling_anchor:
        return DayResult(
            symbol=symbol,
            session_date=session_date,
            terminal_state=StrategyState.SESSION_ABORTED,
            zones=None,
            trades=(),
        )

    exec_bars = [
        b
        for b in sorted_bars
        if b.close_time(config.bar_minutes) >= time(10, 20, 0)
    ]

    roll_times = _rolling_anchor_times(config)
    state = StrategyState.SCAN_ZONES if zones is not None else StrategyState.WAIT_FOR_1015
    roof_used = False
    floor_used = False
    trades_today = 0
    signal_candle: Candle | None = None
    active_pos: ActivePosition | None = None
    completed_trades: list[TradeRecord] = []

    for bar in exec_bars:
        bar_close_t = bar.close_time(config.bar_minutes)

        if state in (StrategyState.SESSION_DONE, StrategyState.SESSION_ABORTED):
            break

        if state in (StrategyState.IN_SHORT, StrategyState.IN_LONG):
            assert active_pos is not None
            exit_info = _check_active_exit(active_pos, bar, config)
            if exit_info is not None:
                exit_price, exit_reason = exit_info
                exit_dt = bar.timestamp + timedelta(minutes=config.bar_minutes)
                completed_trades.append(
                    _build_trade_record(
                        symbol, session_date, active_pos, exit_dt, exit_price, exit_reason
                    )
                )
                active_pos = None
                trades_today += 1
                state = (
                    StrategyState.SESSION_DONE
                    if exit_reason == "EOD_SQUAREOFF"
                    else StrategyState.SCAN_ZONES
                )
            continue

        if zones is not None and state in (
            StrategyState.ROOF_SIGNAL_PENDING,
            StrategyState.FLOOR_SIGNAL_PENDING,
        ):
            assert signal_candle is not None
            if bar_close_t >= config.entry_cutoff_time:
                signal_candle = None
                state = StrategyState.SESSION_DONE
                continue
            pending_side: Side = (
                "SHORT" if state == StrategyState.ROOF_SIGNAL_PENDING else "LONG"
            )
            pos = _try_enter_from_pending(pending_side, signal_candle, bar, zones, config)
            signal_candle = None
            if pos is None:
                state = StrategyState.SCAN_ZONES
            else:
                active_pos = pos
                if config.one_trade_per_zone:
                    if pending_side == "SHORT":
                        roof_used = True
                    else:
                        floor_used = True
                state = (
                    StrategyState.IN_SHORT if pending_side == "SHORT" else StrategyState.IN_LONG
                )
                continue
        elif zones is not None and state == StrategyState.SCAN_ZONES:
            if bar_close_t >= config.entry_cutoff_time or trades_today >= config.max_trades_per_day:
                state = StrategyState.SESSION_DONE
                continue

            if not roof_used and touches_roof(bar, zones) and is_strong_red(bar, config):
                signal_candle = bar
                state = StrategyState.ROOF_SIGNAL_PENDING
            elif not floor_used and touches_floor(bar, zones) and is_strong_green(bar, config):
                signal_candle = bar
                state = StrategyState.FLOOR_SIGNAL_PENDING

        if (
            config.rolling_anchor
            and trades_today == 0
            and active_pos is None
            and bar_close_t in roll_times
        ):
            win_start = (datetime.combine(session_date, bar_close_t) - timedelta(hours=1)).time()
            new_zones = _build_zones_for_window(sorted_bars, win_start, bar_close_t, config)
            signal_candle = None
            roof_used = False
            floor_used = False
            if new_zones is not None:
                zones = new_zones
                state = StrategyState.SCAN_ZONES
            else:
                zones = None
                state = (
                    StrategyState.SESSION_ABORTED
                    if bar_close_t >= config.rolling_anchor_end_time
                    else StrategyState.WAIT_FOR_1015
                )

    if active_pos is not None and exec_bars:
        last_bar = exec_bars[-1]
        exit_dt = last_bar.timestamp + timedelta(minutes=config.bar_minutes)
        completed_trades.append(
            _build_trade_record(
                symbol,
                session_date,
                active_pos,
                exit_dt,
                last_bar.close,
                "MARK_TO_MARKET",
            )
        )
        state = StrategyState.SESSION_DONE

    return DayResult(
        symbol=symbol,
        session_date=session_date,
        terminal_state=state,
        zones=zones,
        trades=tuple(completed_trades),
    )


def _max_drawdown(values: Sequence[float]) -> float:
    peak = 0.0
    cum = 0.0
    max_dd = 0.0
    for val in values:
        cum += val
        if cum > peak:
            peak = cum
        dd = peak - cum
        if dd > max_dd:
            max_dd = dd
    return max_dd


def run_backtest(
    symbol: str,
    bars_by_day: Mapping[date, Sequence[Candle]],
    cfg: RoofFloorConfig | None = None,
) -> BacktestSummary:
    """Run the Roof & Floor reversal strategy across all provided trading days."""
    config = cfg or RoofFloorConfig()
    ordered_dates = sorted(bars_by_day.keys())
    days = tuple(
        run_session(symbol, day, bars_by_day[day], config) for day in ordered_dates
    )
    all_trades = tuple(t for d in days for t in d.trades)
    aborted_days = sum(1 for d in days if d.terminal_state == StrategyState.SESSION_ABORTED)

    wins = sum(1 for t in all_trades if t.pnl_points > 0.0)
    losses = sum(1 for t in all_trades if t.pnl_points <= 0.0)
    eod_exits = sum(1 for t in all_trades if t.exit_reason in ("EOD_SQUAREOFF", "MARK_TO_MARKET"))
    total_trades = len(all_trades)
    win_rate = (wins / total_trades * 100.0) if total_trades else 0.0

    pnl_list = [t.pnl_points for t in all_trades]
    r_list = [t.r_multiple for t in all_trades]
    total_pnl = sum(pnl_list)
    total_r = sum(r_list)
    avg_r = (total_r / total_trades) if total_trades else 0.0

    gross_profit = sum(p for p in pnl_list if p > 0.0)
    gross_loss = abs(sum(p for p in pnl_list if p < 0.0))
    if gross_loss > 0.0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0.0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    return BacktestSummary(
        symbol=symbol,
        start_date=ordered_dates[0] if ordered_dates else None,
        end_date=ordered_dates[-1] if ordered_dates else None,
        trading_days=len(ordered_dates),
        aborted_days=aborted_days,
        total_trades=total_trades,
        wins=wins,
        losses=losses,
        eod_exits=eod_exits,
        win_rate_pct=win_rate,
        total_pnl_points=total_pnl,
        total_r=total_r,
        avg_r=avg_r,
        profit_factor=profit_factor,
        max_drawdown_points=_max_drawdown(pnl_list),
        max_drawdown_r=_max_drawdown(r_list),
        trades=all_trades,
        days=days,
    )
