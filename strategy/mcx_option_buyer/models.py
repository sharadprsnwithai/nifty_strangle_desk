"""Lossless JSON-serializable configuration and state models for MCX option buying."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Tuple


@dataclass(frozen=True)
class McxOptionBuyerConfig:
    """Runtime configuration for the MCX Bullion regime-aligned Donchian option buyer."""

    symbols: Tuple[str, ...] = ("GOLDM", "SILVERM")
    lots: int = 1
    mode: str = "PAPER"
    strategy_mode: str = "SWING"  # SWING (15m 4-day hold) or INTRADAY (60m US-window)
    product: str = "NRML"
    min_dte: int = 8
    pre_expiry_exit_dte: int = 3
    itm_steps: int = 1
    hard_opt_sl_pct: float = 0.28
    chandelier_atr_mult: float = 5.5
    max_bars_hold: int = 224
    iv_percentile_cap: float = 0.80
    max_spread_pct: float = 0.015
    min_oi: int = 100
    min_premium: float = 5.0
    poll_interval_sec: int = 60
    ignore_holidays: bool = False
    intraday_squareoff_ist: str = "23:10"
    state_file: str = "data/mcx_option_buyer_state.json"
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_intraday(self) -> bool:
        return self.strategy_mode.upper() == "INTRADAY"

    @property
    def bar_interval(self) -> str:
        return "60minute" if self.is_intraday else "15minute"

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "McxOptionBuyerConfig":
        known = {
            "symbols",
            "lots",
            "mode",
            "strategy_mode",
            "product",
            "min_dte",
            "pre_expiry_exit_dte",
            "itm_steps",
            "hard_opt_sl_pct",
            "chandelier_atr_mult",
            "max_bars_hold",
            "iv_percentile_cap",
            "max_spread_pct",
            "min_oi",
            "min_premium",
            "poll_interval_sec",
            "ignore_holidays",
            "intraday_squareoff_ist",
            "state_file",
        }
        extra = {k: v for k, v in data.items() if k not in known}
        raw_syms = data.get("symbols")
        if isinstance(raw_syms, (list, tuple)) and raw_syms:
            symbols = tuple(str(s).upper().strip() for s in raw_syms if str(s).strip())
        elif isinstance(raw_syms, str) and raw_syms.strip():
            symbols = tuple(s.strip().upper() for s in raw_syms.split(",") if s.strip())
        else:
            symbols = ("GOLDM", "SILVERM")

        strategy_mode = str(data.get("strategy_mode", "SWING")).upper()
        if strategy_mode not in ("SWING", "INTRADAY"):
            raise ValueError(f"Unsupported strategy_mode: {strategy_mode}")

        raw_lots = data.get("lots")
        raw_min_dte = data.get("min_dte")
        raw_pre_exp = data.get("pre_expiry_exit_dte")
        raw_itm = data.get("itm_steps")
        raw_sl = data.get("hard_opt_sl_pct")
        raw_chan = data.get("chandelier_atr_mult")
        raw_hold = data.get("max_bars_hold")
        raw_iv_cap = data.get("iv_percentile_cap")
        raw_spread = data.get("max_spread_pct")
        raw_oi = data.get("min_oi")
        raw_min_prem = data.get("min_premium")
        raw_poll = data.get("poll_interval_sec")

        default_chan = 2.2 if strategy_mode == "INTRADAY" else 5.5
        default_hold = 12 if strategy_mode == "INTRADAY" else 224
        default_product = "NRML"

        return cls(
            symbols=symbols,
            lots=int(raw_lots) if raw_lots is not None else 1,
            mode=str(data.get("mode", "PAPER")).upper(),
            strategy_mode=strategy_mode,
            product=str(data.get("product", default_product)).upper(),
            min_dte=int(raw_min_dte) if raw_min_dte is not None else 8,
            pre_expiry_exit_dte=int(raw_pre_exp) if raw_pre_exp is not None else 3,
            itm_steps=int(raw_itm) if raw_itm is not None else 1,
            hard_opt_sl_pct=float(raw_sl) if raw_sl is not None else 0.28,
            chandelier_atr_mult=float(raw_chan) if raw_chan is not None else default_chan,
            max_bars_hold=int(raw_hold) if raw_hold is not None else default_hold,
            iv_percentile_cap=float(raw_iv_cap) if raw_iv_cap is not None else 0.80,
            max_spread_pct=float(raw_spread) if raw_spread is not None else 0.015,
            min_oi=int(raw_oi) if raw_oi is not None else 100,
            min_premium=float(raw_min_prem) if raw_min_prem is not None else 5.0,
            poll_interval_sec=int(raw_poll) if raw_poll is not None else 60,
            ignore_holidays=bool(data.get("ignore_holidays", False)),
            intraday_squareoff_ist=str(data.get("intraday_squareoff_ist", "23:10")),
            state_file=str(data.get("state_file", "data/mcx_option_buyer_state.json")),
            extra=extra,
        )

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["symbols"] = list(self.symbols)
        extra = out.pop("extra", {})
        out.update(extra)
        return out


@dataclass
class OptionBuyerPositionState:
    """Lossless JSON-persisted single-symbol long option lifecycle state."""

    status: str = "IDLE"  # IDLE | ENTERING | OPEN | EXITING
    mode: str = ""
    symbol: str = "GOLDM"
    direction: str = ""  # BULL | BEAR
    opt_type: str = ""  # CE | PE
    opt_expiry: str = ""
    fut_symbol: str = ""
    fut_token: int = 0
    opt_tsym: str = ""
    strike: float = 0.0
    lots: int = 0
    filled_qty: int = 0
    contract_multiplier: int = 10
    entry_price: float = 0.0
    entry_spot: float = 0.0
    entry_fee: float = 0.0
    entry_time: str = ""
    entry_bar_ts: str = ""
    best_spot: float = 0.0
    bars_held: int = 0
    last_spot: float = 0.0
    last_opt_bid: float = 0.0
    last_checked_at: str = ""
    last_bar_ts: str = ""
    last_signal_bar_ts: str = ""
    entry_order_id: str = ""
    exit_order_id: str = ""
    exit_filled_qty: int = 0
    exit_price: float = 0.0
    pending_exit_reason: str = ""
    unresolved_order_id: str = ""
    unresolved_order_side: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OptionBuyerPositionState":
        known = {
            "status",
            "mode",
            "symbol",
            "direction",
            "opt_type",
            "opt_expiry",
            "fut_symbol",
            "fut_token",
            "opt_tsym",
            "strike",
            "lots",
            "filled_qty",
            "contract_multiplier",
            "entry_price",
            "entry_spot",
            "entry_fee",
            "entry_time",
            "entry_bar_ts",
            "best_spot",
            "bars_held",
            "last_spot",
            "last_opt_bid",
            "last_checked_at",
            "last_bar_ts",
            "last_signal_bar_ts",
            "entry_order_id",
            "exit_order_id",
            "exit_filled_qty",
            "exit_price",
            "pending_exit_reason",
            "unresolved_order_id",
            "unresolved_order_side",
        }
        extra = {k: v for k, v in data.items() if k not in known}
        raw_ftok = data.get("fut_token")
        raw_strike = data.get("strike")
        raw_lots = data.get("lots")
        raw_fqty = data.get("filled_qty")
        raw_mult = data.get("contract_multiplier")
        raw_epx = data.get("entry_price")
        raw_espot = data.get("entry_spot")
        raw_efee = data.get("entry_fee")
        raw_bspot = data.get("best_spot")
        raw_bars = data.get("bars_held")
        raw_lspot = data.get("last_spot")
        raw_lbid = data.get("last_opt_bid")
        raw_ex_qty = data.get("exit_filled_qty")
        raw_ex_px = data.get("exit_price")
        return cls(
            status=str(data.get("status", "IDLE")),
            mode=str(data.get("mode", "")),
            symbol=str(data.get("symbol", "GOLDM")),
            direction=str(data.get("direction", "")),
            opt_type=str(data.get("opt_type", "")),
            opt_expiry=str(data.get("opt_expiry", "")),
            fut_symbol=str(data.get("fut_symbol", "")),
            fut_token=int(raw_ftok) if raw_ftok is not None else 0,
            opt_tsym=str(data.get("opt_tsym", "")),
            strike=float(raw_strike) if raw_strike is not None else 0.0,
            lots=int(raw_lots) if raw_lots is not None else 0,
            filled_qty=int(raw_fqty) if raw_fqty is not None else 0,
            contract_multiplier=int(raw_mult) if raw_mult is not None else 10,
            entry_price=float(raw_epx) if raw_epx is not None else 0.0,
            entry_spot=float(raw_espot) if raw_espot is not None else 0.0,
            entry_fee=float(raw_efee) if raw_efee is not None else 0.0,
            entry_time=str(data.get("entry_time", "")),
            entry_bar_ts=str(data.get("entry_bar_ts", "")),
            best_spot=float(raw_bspot) if raw_bspot is not None else 0.0,
            bars_held=int(raw_bars) if raw_bars is not None else 0,
            last_spot=float(raw_lspot) if raw_lspot is not None else 0.0,
            last_opt_bid=float(raw_lbid) if raw_lbid is not None else 0.0,
            last_checked_at=str(data.get("last_checked_at", "")),
            last_bar_ts=str(data.get("last_bar_ts", "")),
            last_signal_bar_ts=str(data.get("last_signal_bar_ts", "")),
            entry_order_id=str(data.get("entry_order_id", "")),
            exit_order_id=str(data.get("exit_order_id", "")),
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
        self.opt_expiry = ""
        self.fut_symbol = ""
        self.fut_token = 0
        self.opt_tsym = ""
        self.strike = 0.0
        self.lots = 0
        self.filled_qty = 0
        self.entry_price = 0.0
        self.entry_spot = 0.0
        self.entry_fee = 0.0
        self.entry_time = ""
        self.entry_bar_ts = ""
        self.best_spot = 0.0
        self.bars_held = 0
        self.last_spot = 0.0
        self.last_opt_bid = 0.0
        self.last_checked_at = ""
        self.last_bar_ts = ""
        self.entry_order_id = ""
        self.exit_order_id = ""
        self.exit_filled_qty = 0
        self.exit_price = 0.0
        self.pending_exit_reason = ""
        self.unresolved_order_id = ""
        self.unresolved_order_side = ""


@dataclass
class OptionBuyerDeskState:
    """Lossless multi-symbol state container persisted across desk restarts."""

    mode: str = ""
    strategy_mode: str = "SWING"
    positions: Dict[str, OptionBuyerPositionState] = field(default_factory=dict)
    closed_trades: List[Dict[str, Any]] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OptionBuyerDeskState":
        known = {"mode", "strategy_mode", "positions", "closed_trades"}
        extra = {k: v for k, v in data.items() if k not in known}
        raw_pos = data.get("positions")
        positions: Dict[str, OptionBuyerPositionState] = {}
        if isinstance(raw_pos, dict):
            for sym, pdata in raw_pos.items():
                if isinstance(pdata, dict):
                    positions[str(sym).upper()] = OptionBuyerPositionState.from_dict(pdata)
        raw_closed = data.get("closed_trades")
        closed = list(raw_closed) if isinstance(raw_closed, list) else []
        return cls(
            mode=str(data.get("mode", "")),
            strategy_mode=str(data.get("strategy_mode", "SWING")),
            positions=positions,
            closed_trades=closed,
            extra=extra,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "strategy_mode": self.strategy_mode,
            "positions": {sym: pos.to_dict() for sym, pos in self.positions.items()},
            "closed_trades": list(self.closed_trades),
            **self.extra,
        }

    def get_position(self, symbol: str, multiplier: int, mode: str) -> OptionBuyerPositionState:
        sym_u = symbol.upper()
        pos = self.positions.get(sym_u)
        if pos is None:
            pos = OptionBuyerPositionState(symbol=sym_u, contract_multiplier=multiplier, mode=mode)
            self.positions[sym_u] = pos
        return pos
