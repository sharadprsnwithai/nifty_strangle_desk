"""Lossless JSON-serializable configuration and state models for 0-DTE index gamma-blast buying."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Tuple


@dataclass(frozen=True)
class IndexGammaBuyerConfig:
    """Runtime configuration for the NIFTY (NFO) & SENSEX (BFO) 0-DTE gamma-blast buyer."""

    symbols: Tuple[str, ...] = ("NIFTY", "SENSEX")
    lots: int = 1
    mode: str = "PAPER"
    product: str = "MIS"
    max_dte: int = 0
    signal_mode: str = "DAY_HL_5M"  # DAY_HL_5M (2-ITM 5m Day-HL + ADX + EMA9) or COIL_1M
    scan_start_ist: str = "12:30"
    entry_cutoff_ist: str = "14:40"
    squareoff_ist: str = "15:15"
    min_adx: float = 20.0
    spot_exit_ema_span: int = 9
    coil_bars_1m: int = 15
    coil_max_range_pct: float = 0.0022
    vol_surge_mult: float = 0.0
    require_oi_unwind: bool = False
    strike_offsets: Tuple[int, ...] = (-2, -1)
    max_spread_pct: float = 0.015
    min_oi: int = 1000
    hard_sl_pct: float = 0.30
    time_stop_minutes: int = 0
    time_stop_min_gain_pct: float = 0.20
    scale_out_trigger_pct: float = 0.0
    trail_arm_gain_pct: float = 0.0
    trail_drawdown_pct: float = 0.0
    max_trades_per_symbol_per_day: int = 1
    cooldown_minutes: int = 15
    poll_interval_sec: int = 5
    record_snapshots: bool = True
    ignore_holidays: bool = False
    state_file: str = "data/index_gamma_buyer_state.json"
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "IndexGammaBuyerConfig":
        known = {
            "symbols",
            "lots",
            "mode",
            "product",
            "max_dte",
            "signal_mode",
            "scan_start_ist",
            "entry_cutoff_ist",
            "squareoff_ist",
            "min_adx",
            "spot_exit_ema_span",
            "coil_bars_1m",
            "coil_max_range_pct",
            "vol_surge_mult",
            "require_oi_unwind",
            "strike_offsets",
            "max_spread_pct",
            "min_oi",
            "hard_sl_pct",
            "time_stop_minutes",
            "time_stop_min_gain_pct",
            "scale_out_trigger_pct",
            "trail_arm_gain_pct",
            "trail_drawdown_pct",
            "max_trades_per_symbol_per_day",
            "cooldown_minutes",
            "poll_interval_sec",
            "record_snapshots",
            "ignore_holidays",
            "state_file",
        }
        extra = {k: v for k, v in data.items() if k not in known}
        raw_syms = data.get("symbols")
        if isinstance(raw_syms, (list, tuple)) and raw_syms:
            symbols = tuple(str(s).upper().strip() for s in raw_syms if str(s).strip())
        elif isinstance(raw_syms, str) and raw_syms.strip():
            symbols = tuple(s.strip().upper() for s in raw_syms.split(",") if s.strip())
        else:
            symbols = ("NIFTY", "SENSEX")

        signal_mode = str(data.get("signal_mode", "DAY_HL_5M")).upper()
        if signal_mode not in ("DAY_HL_5M", "COIL_1M"):
            raise ValueError(f"Unsupported signal_mode: {signal_mode}")

        raw_offsets = data.get("strike_offsets")
        if isinstance(raw_offsets, (list, tuple)) and raw_offsets:
            offsets = tuple(int(x) for x in raw_offsets)
        elif isinstance(raw_offsets, str) and raw_offsets.strip():
            offsets = tuple(int(x.strip()) for x in raw_offsets.split(",") if x.strip())
        else:
            offsets = (-2, -1) if signal_mode == "DAY_HL_5M" else (0, 1)

        raw_lots = data.get("lots")
        raw_max_dte = data.get("max_dte")
        raw_min_adx = data.get("min_adx")
        raw_ema_span = data.get("spot_exit_ema_span")
        raw_coil_bars = data.get("coil_bars_1m")
        raw_coil_pct = data.get("coil_max_range_pct")
        raw_vol_mult = data.get("vol_surge_mult")
        raw_spread = data.get("max_spread_pct")
        raw_oi = data.get("min_oi")
        raw_sl = data.get("hard_sl_pct")
        raw_ts_min = data.get("time_stop_minutes")
        raw_ts_gain = data.get("time_stop_min_gain_pct")
        raw_scale = data.get("scale_out_trigger_pct")
        raw_tarm = data.get("trail_arm_gain_pct")
        raw_tdd = data.get("trail_drawdown_pct")
        raw_max_tr = data.get("max_trades_per_symbol_per_day")
        raw_cd = data.get("cooldown_minutes")
        raw_poll = data.get("poll_interval_sec")

        is_coil = signal_mode == "COIL_1M"
        return cls(
            symbols=symbols,
            lots=int(raw_lots) if raw_lots is not None else 1,
            mode=str(data.get("mode", "PAPER")).upper(),
            product=str(data.get("product", "MIS")).upper(),
            max_dte=int(raw_max_dte) if raw_max_dte is not None else 0,
            signal_mode=signal_mode,
            scan_start_ist=str(data.get("scan_start_ist", "13:15" if is_coil else "12:30")),
            entry_cutoff_ist=str(data.get("entry_cutoff_ist", "14:50" if is_coil else "14:40")),
            squareoff_ist=str(data.get("squareoff_ist", "15:15")),
            min_adx=float(raw_min_adx) if raw_min_adx is not None else 20.0,
            spot_exit_ema_span=int(raw_ema_span) if raw_ema_span is not None else (0 if is_coil else 9),
            coil_bars_1m=int(raw_coil_bars) if raw_coil_bars is not None else 15,
            coil_max_range_pct=float(raw_coil_pct) if raw_coil_pct is not None else 0.0022,
            vol_surge_mult=float(raw_vol_mult) if raw_vol_mult is not None else (2.0 if is_coil else 0.0),
            require_oi_unwind=bool(data.get("require_oi_unwind", is_coil)),
            strike_offsets=offsets,
            max_spread_pct=float(raw_spread) if raw_spread is not None else 0.015,
            min_oi=int(raw_oi) if raw_oi is not None else 1000,
            hard_sl_pct=float(raw_sl) if raw_sl is not None else (0.28 if is_coil else 0.30),
            time_stop_minutes=int(raw_ts_min) if raw_ts_min is not None else (7 if is_coil else 0),
            time_stop_min_gain_pct=float(raw_ts_gain) if raw_ts_gain is not None else 0.20,
            scale_out_trigger_pct=float(raw_scale) if raw_scale is not None else (0.80 if is_coil else 0.0),
            trail_arm_gain_pct=float(raw_tarm) if raw_tarm is not None else (0.35 if is_coil else 0.0),
            trail_drawdown_pct=float(raw_tdd) if raw_tdd is not None else (0.22 if is_coil else 0.0),
            max_trades_per_symbol_per_day=int(raw_max_tr) if raw_max_tr is not None else (2 if is_coil else 1),
            cooldown_minutes=int(raw_cd) if raw_cd is not None else 15,
            poll_interval_sec=int(raw_poll) if raw_poll is not None else 5,
            record_snapshots=bool(data.get("record_snapshots", True)),
            ignore_holidays=bool(data.get("ignore_holidays", False)),
            state_file=str(data.get("state_file", "data/index_gamma_buyer_state.json")),
            extra=extra,
        )

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["symbols"] = list(self.symbols)
        out["strike_offsets"] = list(self.strike_offsets)
        extra = out.pop("extra", {})
        out.update(extra)
        return out


@dataclass
class GammaBuyerPositionState:
    """Lossless JSON-persisted single-index long option lifecycle state."""

    status: str = "IDLE"  # IDLE | ENTERING | OPEN | EXITING
    trade_date: str = ""
    mode: str = ""
    symbol: str = "NIFTY"
    direction: str = ""  # BULL | BEAR
    opt_type: str = ""  # CE | PE
    opt_tsym: str = ""
    opt_exchange: str = "NFO"
    opt_token: int = 0
    strike: float = 0.0
    opt_expiry: str = ""
    lot_size: int = 65
    lots: int = 0
    filled_qty: int = 0
    entry_price: float = 0.0
    entry_spot: float = 0.0
    entry_time: str = ""
    entry_bar_ts: str = ""
    peak_price: float = 0.0
    last_opt_bid: float = 0.0
    last_spot: float = 0.0
    last_checked_at: str = ""
    last_signal_bar_ts: str = ""
    scaled_out: bool = False
    trail_armed: bool = False
    trades_today: int = 0
    cooldown_until: str = ""
    entry_order_id: str = ""
    entry_order_ids: List[str] = field(default_factory=list)
    exit_order_id: str = ""
    exit_order_ids: List[str] = field(default_factory=list)
    exit_filled_qty: int = 0
    exit_price: float = 0.0
    pending_exit_reason: str = ""
    unresolved_order_id: str = ""
    unresolved_order_side: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GammaBuyerPositionState":
        known = {
            "status",
            "trade_date",
            "mode",
            "symbol",
            "direction",
            "opt_type",
            "opt_tsym",
            "opt_exchange",
            "opt_token",
            "strike",
            "opt_expiry",
            "lot_size",
            "lots",
            "filled_qty",
            "entry_price",
            "entry_spot",
            "entry_time",
            "entry_bar_ts",
            "peak_price",
            "last_opt_bid",
            "last_spot",
            "last_checked_at",
            "last_signal_bar_ts",
            "scaled_out",
            "trail_armed",
            "trades_today",
            "cooldown_until",
            "entry_order_id",
            "entry_order_ids",
            "exit_order_id",
            "exit_order_ids",
            "exit_filled_qty",
            "exit_price",
            "pending_exit_reason",
            "unresolved_order_id",
            "unresolved_order_side",
        }
        extra = {k: v for k, v in data.items() if k not in known}
        raw_tok = data.get("opt_token")
        raw_strike = data.get("strike")
        raw_lsize = data.get("lot_size")
        raw_lots = data.get("lots")
        raw_fqty = data.get("filled_qty")
        raw_epx = data.get("entry_price")
        raw_espot = data.get("entry_spot")
        raw_peak = data.get("peak_price")
        raw_lbid = data.get("last_opt_bid")
        raw_lspot = data.get("last_spot")
        raw_trades = data.get("trades_today")
        raw_ex_qty = data.get("exit_filled_qty")
        raw_ex_px = data.get("exit_price")
        raw_eids = data.get("entry_order_ids")
        raw_xids = data.get("exit_order_ids")
        return cls(
            status=str(data.get("status", "IDLE")),
            trade_date=str(data.get("trade_date", "")),
            mode=str(data.get("mode", "")),
            symbol=str(data.get("symbol", "NIFTY")),
            direction=str(data.get("direction", "")),
            opt_type=str(data.get("opt_type", "")),
            opt_tsym=str(data.get("opt_tsym", "")),
            opt_exchange=str(data.get("opt_exchange", "NFO")),
            opt_token=int(raw_tok) if raw_tok is not None else 0,
            strike=float(raw_strike) if raw_strike is not None else 0.0,
            opt_expiry=str(data.get("opt_expiry", "")),
            lot_size=int(raw_lsize) if raw_lsize is not None else 65,
            lots=int(raw_lots) if raw_lots is not None else 0,
            filled_qty=int(raw_fqty) if raw_fqty is not None else 0,
            entry_price=float(raw_epx) if raw_epx is not None else 0.0,
            entry_spot=float(raw_espot) if raw_espot is not None else 0.0,
            entry_time=str(data.get("entry_time", "")),
            entry_bar_ts=str(data.get("entry_bar_ts", "")),
            peak_price=float(raw_peak) if raw_peak is not None else 0.0,
            last_opt_bid=float(raw_lbid) if raw_lbid is not None else 0.0,
            last_spot=float(raw_lspot) if raw_lspot is not None else 0.0,
            last_checked_at=str(data.get("last_checked_at", "")),
            last_signal_bar_ts=str(data.get("last_signal_bar_ts", "")),
            scaled_out=bool(data.get("scaled_out", False)),
            trail_armed=bool(data.get("trail_armed", False)),
            trades_today=int(raw_trades) if raw_trades is not None else 0,
            cooldown_until=str(data.get("cooldown_until", "")),
            entry_order_id=str(data.get("entry_order_id", "")),
            entry_order_ids=[str(x) for x in raw_eids if x] if isinstance(raw_eids, list) else [],
            exit_order_id=str(data.get("exit_order_id", "")),
            exit_order_ids=[str(x) for x in raw_xids if x] if isinstance(raw_xids, list) else [],
            exit_filled_qty=int(raw_ex_qty) if raw_ex_qty is not None else 0,
            exit_price=float(raw_ex_px) if raw_ex_px is not None else 0.0,
            pending_exit_reason=str(data.get("pending_exit_reason", "")),
            unresolved_order_id=str(data.get("unresolved_order_id", "")),
            unresolved_order_side=str(data.get("unresolved_order_side", "")),
            extra=extra,
        )

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        extra = out.pop("extra", {})
        out.update(extra)
        return out

    def reset_active_leg(self) -> None:
        self.status = "IDLE"
        self.direction = ""
        self.opt_type = ""
        self.opt_tsym = ""
        self.opt_token = 0
        self.strike = 0.0
        self.opt_expiry = ""
        self.lots = 0
        self.filled_qty = 0
        self.entry_price = 0.0
        self.entry_spot = 0.0
        self.entry_time = ""
        self.entry_bar_ts = ""
        self.peak_price = 0.0
        self.last_opt_bid = 0.0
        self.last_spot = 0.0
        self.last_checked_at = ""
        self.scaled_out = False
        self.trail_armed = False
        self.entry_order_id = ""
        self.entry_order_ids = []
        self.exit_order_id = ""
        self.exit_order_ids = []
        self.exit_filled_qty = 0
        self.exit_price = 0.0
        self.pending_exit_reason = ""
        self.unresolved_order_id = ""
        self.unresolved_order_side = ""

    def rollover_day(self, today_str: str) -> None:
        if self.trade_date == today_str:
            return
        self.trade_date = today_str
        self.trades_today = 0
        self.cooldown_until = ""
        self.last_signal_bar_ts = ""


@dataclass
class GammaBuyerDeskState:
    """Lossless multi-symbol state container persisted across desk restarts."""

    mode: str = "PAPER"
    positions: Dict[str, GammaBuyerPositionState] = field(default_factory=dict)
    oi_peaks: Dict[str, Dict[str, int]] = field(default_factory=dict)
    closed_trades: List[Dict[str, Any]] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GammaBuyerDeskState":
        known = {"mode", "positions", "oi_peaks", "closed_trades"}
        extra = {k: v for k, v in data.items() if k not in known}
        raw_pos = data.get("positions")
        positions: Dict[str, GammaBuyerPositionState] = {}
        if isinstance(raw_pos, dict):
            for sym, pdata in raw_pos.items():
                if isinstance(pdata, dict):
                    positions[str(sym).upper()] = GammaBuyerPositionState.from_dict(pdata)
        raw_oi = data.get("oi_peaks")
        oi_peaks: Dict[str, Dict[str, int]] = {}
        if isinstance(raw_oi, dict):
            for tsym, od in raw_oi.items():
                if isinstance(od, dict):
                    oi_peaks[str(tsym)] = {
                        "prev_oi": int(od.get("prev_oi") or 0),
                        "peak_oi": int(od.get("peak_oi") or 0),
                    }
        raw_closed = data.get("closed_trades")
        closed = list(raw_closed) if isinstance(raw_closed, list) else []
        return cls(
            mode=str(data.get("mode", "PAPER")),
            positions=positions,
            oi_peaks=oi_peaks,
            closed_trades=closed,
            extra=extra,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "positions": {sym: pos.to_dict() for sym, pos in self.positions.items()},
            "oi_peaks": dict(self.oi_peaks),
            "closed_trades": list(self.closed_trades),
            **self.extra,
        }

    def get_position(
        self,
        symbol: str,
        lot_size: int,
        exchange: str,
        mode: str,
    ) -> GammaBuyerPositionState:
        sym_u = symbol.upper()
        pos = self.positions.get(sym_u)
        if pos is None:
            pos = GammaBuyerPositionState(
                symbol=sym_u,
                lot_size=lot_size,
                opt_exchange=exchange,
                mode=mode,
            )
            self.positions[sym_u] = pos
        return pos


__all__ = [
    "GammaBuyerDeskState",
    "GammaBuyerPositionState",
    "IndexGammaBuyerConfig",
]
