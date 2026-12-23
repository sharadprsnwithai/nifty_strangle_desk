"""Lossless configuration and persisted position state models for High-Beta Top 50 4%-OTM Put Seller."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Tuple


@dataclass(frozen=True)
class HbPutSellerConfig:
    """Runtime configuration for the High-Beta Top 50 4%-OTM Put Selling Desk."""

    mode: str = "PAPER"
    product: str = "NRML"
    max_positions: int = 4
    lots_per_stock: int = 1
    top_beta_n: int = 50
    min_beta: float = 1.10
    beta_lookback_days: int = 60
    min_turnover_cr: float = 25.0
    otm_pct: float = 0.04
    min_entry_dte: int = 7
    exit_dte: int = 2
    tp_credit_pct: float = 0.60
    rsi_period: int = 14
    rsi_threshold: float = 50.0
    ema_band_period: int = 20
    ema_trend_period: int = 200
    min_credit_rs: float = 1500.0
    max_spread_pct: float = 0.02
    min_oi: int = 100
    entry_time_ist: str = "15:20"
    entry_cutoff_ist: str = "15:28"
    poll_interval_sec: int = 60
    universe_refresh_days: int = 7
    excluded_symbols: Tuple[str, ...] = ()
    skip_event_days: bool = True
    nifty_ema50_gate: bool = False
    vix_spike_block: bool = False
    vix_max_level: float = 22.0
    vix_spike_ratio: float = 1.15
    max_total_margin_rs: float = 0.0
    max_per_sector: int = 0
    nrml_margin_pct: float = 0.22
    trail_lock_trigger_pct: float = 0.0
    trail_lock_floor_pct: float = 0.15
    check_earnings: bool = False
    earnings_avoid_days: int = 5
    earnings_exit_days: int = 2
    earnings_file: str = "data/hb_earnings_calendar.json"
    ignore_holidays: bool = False
    state_file: str = "data/hb_put_seller_state.json"
    universe_file: str = "data/hb_top50_fno_universe.json"
    ledger_file: str = "data/hb_put_seller_ledger.csv"
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.max_per_sector < 0:
            raise ValueError(f"max_per_sector cannot be negative, got {self.max_per_sector}")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HbPutSellerConfig":
        known = {
            "mode", "product", "max_positions", "lots_per_stock", "top_beta_n",
            "min_beta", "beta_lookback_days", "min_turnover_cr", "otm_pct",
            "min_entry_dte", "exit_dte", "tp_credit_pct", "rsi_period",
            "rsi_threshold", "ema_band_period", "ema_trend_period",
            "min_credit_rs", "max_spread_pct", "min_oi", "entry_time_ist",
            "entry_cutoff_ist", "poll_interval_sec", "universe_refresh_days",
            "excluded_symbols", "skip_event_days", "nifty_ema50_gate",
            "vix_spike_block", "vix_max_level", "vix_spike_ratio",
            "max_total_margin_rs", "max_per_sector", "nrml_margin_pct",
            "trail_lock_trigger_pct", "trail_lock_floor_pct",
            "check_earnings", "earnings_avoid_days", "earnings_exit_days",
            "earnings_file", "ignore_holidays",
            "state_file", "universe_file", "ledger_file",
        }
        extra = {k: v for k, v in data.items() if k not in known}
        raw_excl = data.get("excluded_symbols")
        excl = tuple(str(x).strip().upper() for x in raw_excl) if isinstance(raw_excl, (list, tuple)) else ()
        return cls(
            mode=str(data.get("mode", "PAPER")).upper(),
            product=str(data.get("product", "NRML")).upper(),
            max_positions=int(data["max_positions"]) if data.get("max_positions") is not None else 4,
            lots_per_stock=int(data["lots_per_stock"]) if data.get("lots_per_stock") is not None else 1,
            top_beta_n=int(data["top_beta_n"]) if data.get("top_beta_n") is not None else 50,
            min_beta=float(data["min_beta"]) if data.get("min_beta") is not None else 1.10,
            beta_lookback_days=int(data["beta_lookback_days"]) if data.get("beta_lookback_days") is not None else 60,
            min_turnover_cr=float(data["min_turnover_cr"]) if data.get("min_turnover_cr") is not None else 25.0,
            otm_pct=float(data["otm_pct"]) if data.get("otm_pct") is not None else 0.04,
            min_entry_dte=int(data["min_entry_dte"]) if data.get("min_entry_dte") is not None else 7,
            exit_dte=int(data["exit_dte"]) if data.get("exit_dte") is not None else 2,
            tp_credit_pct=float(data["tp_credit_pct"]) if data.get("tp_credit_pct") is not None else 0.60,
            rsi_period=int(data["rsi_period"]) if data.get("rsi_period") is not None else 14,
            rsi_threshold=float(data["rsi_threshold"]) if data.get("rsi_threshold") is not None else 50.0,
            ema_band_period=int(data["ema_band_period"]) if data.get("ema_band_period") is not None else 20,
            ema_trend_period=int(data["ema_trend_period"]) if data.get("ema_trend_period") is not None else 200,
            min_credit_rs=float(data["min_credit_rs"]) if data.get("min_credit_rs") is not None else 1500.0,
            max_spread_pct=float(data["max_spread_pct"]) if data.get("max_spread_pct") is not None else 0.02,
            min_oi=int(data["min_oi"]) if data.get("min_oi") is not None else 100,
            entry_time_ist=str(data.get("entry_time_ist", "15:20")),
            entry_cutoff_ist=str(data.get("entry_cutoff_ist", "15:28")),
            poll_interval_sec=int(data["poll_interval_sec"]) if data.get("poll_interval_sec") is not None else 60,
            universe_refresh_days=int(data["universe_refresh_days"]) if data.get("universe_refresh_days") is not None else 7,
            excluded_symbols=excl,
            skip_event_days=bool(data.get("skip_event_days", True)),
            nifty_ema50_gate=bool(data.get("nifty_ema50_gate", False)),
            vix_spike_block=bool(data.get("vix_spike_block", False)),
            vix_max_level=float(data["vix_max_level"]) if data.get("vix_max_level") is not None else 22.0,
            vix_spike_ratio=float(data["vix_spike_ratio"]) if data.get("vix_spike_ratio") is not None else 1.15,
            max_total_margin_rs=float(data["max_total_margin_rs"]) if data.get("max_total_margin_rs") is not None else 0.0,
            max_per_sector=int(data["max_per_sector"]) if data.get("max_per_sector") is not None else 0,
            nrml_margin_pct=float(data["nrml_margin_pct"]) if data.get("nrml_margin_pct") is not None else 0.22,
            trail_lock_trigger_pct=float(data["trail_lock_trigger_pct"]) if data.get("trail_lock_trigger_pct") is not None else 0.0,
            trail_lock_floor_pct=float(data["trail_lock_floor_pct"]) if data.get("trail_lock_floor_pct") is not None else 0.15,
            check_earnings=bool(data.get("check_earnings", False)),
            earnings_avoid_days=int(data["earnings_avoid_days"]) if data.get("earnings_avoid_days") is not None else 5,
            earnings_exit_days=int(data["earnings_exit_days"]) if data.get("earnings_exit_days") is not None else 2,
            earnings_file=str(data.get("earnings_file", "data/hb_earnings_calendar.json")),
            ignore_holidays=bool(data.get("ignore_holidays", False)),
            state_file=str(data.get("state_file", "data/hb_put_seller_state.json")),
            universe_file=str(data.get("universe_file", "data/hb_top50_fno_universe.json")),
            ledger_file=str(data.get("ledger_file", "data/hb_put_seller_ledger.csv")),
            extra=extra,
        )

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        extra = out.pop("extra", {})
        out["excluded_symbols"] = list(self.excluded_symbols)
        out.update(extra)
        return out


@dataclass
class UniverseStock:
    """One ranked high-beta liquid NSE F&O stock in the universe snapshot."""

    symbol: str
    nse_token: int
    beta60: float
    avg_turnover_cr: float
    last_close: float
    lot_size: int
    sector: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UniverseStock":
        known = {"symbol", "nse_token", "beta60", "avg_turnover_cr", "last_close", "lot_size", "sector"}
        extra = {k: v for k, v in data.items() if k not in known}
        return cls(
            symbol=str(data.get("symbol", "")).upper(),
            nse_token=int(data.get("nse_token", 0) or 0),
            beta60=float(data.get("beta60", 0.0) or 0.0),
            avg_turnover_cr=float(data.get("avg_turnover_cr", 0.0) or 0.0),
            last_close=float(data.get("last_close", 0.0) or 0.0),
            lot_size=int(data.get("lot_size", 1) or 1),
            sector=str(data.get("sector", "")).upper(),
            extra=extra,
        )

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        extra = out.pop("extra", {})
        out.update(extra)
        return out


@dataclass
class UniverseSnapshot:
    """Persisted Top-50 High-Beta liquid F&O universe."""

    updated_at: str = ""
    lookback_days: int = 60
    min_beta: float = 1.10
    min_turnover_cr: float = 25.0
    pinned: List[str] = field(default_factory=list)
    excluded: List[str] = field(default_factory=list)
    stocks: List[UniverseStock] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UniverseSnapshot":
        known = {"updated_at", "lookback_days", "min_beta", "min_turnover_cr", "pinned", "excluded", "stocks"}
        extra = {k: v for k, v in data.items() if k not in known}
        raw_stocks = data.get("stocks")
        stocks = [UniverseStock.from_dict(s) for s in raw_stocks if isinstance(s, dict)] if isinstance(raw_stocks, list) else []
        raw_pin = data.get("pinned")
        raw_exc = data.get("excluded")
        return cls(
            updated_at=str(data.get("updated_at", "")),
            lookback_days=int(data.get("lookback_days", 60) or 60),
            min_beta=float(data.get("min_beta", 1.10) or 1.10),
            min_turnover_cr=float(data.get("min_turnover_cr", 25.0) or 25.0),
            pinned=[str(x).upper() for x in raw_pin] if isinstance(raw_pin, list) else [],
            excluded=[str(x).upper() for x in raw_exc] if isinstance(raw_exc, list) else [],
            stocks=stocks,
            extra=extra,
        )

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        extra = out.pop("extra", {})
        out["stocks"] = [s.to_dict() for s in self.stocks]
        out.update(extra)
        return out


@dataclass
class ShortPutPosition:
    """Lossless persisted lifecycle state for one short 4%-OTM Put position."""

    underlying: str
    opt_tsym: str
    strike: float
    expiry: str
    lot_size: int
    tick_size: float = 0.05
    lots: int = 1
    target_qty: int = 0
    filled_qty: int = 0
    exit_filled_qty: int = 0
    status: str = "ENTERING"  # ENTERING | OPEN | EXITING | CLOSED
    entry_price: float = 0.0
    exit_price: float = 0.0
    entry_spot: float = 0.0
    last_spot: float = 0.0
    last_opt_ltp: float = 0.0
    max_profit_pct: float = 0.0
    est_margin_rs: float = 0.0
    entry_time: str = ""
    exit_time: str = ""
    entry_order_id: str = ""
    exit_order_id: str = ""
    unresolved_order_id: str = ""
    unresolved_order_side: str = ""  # ENTRY | EXIT
    pending_exit_reason: str = ""
    beta60: float = 0.0
    ema20_high: float = 0.0
    ema20_low: float = 0.0
    ema200: float = 0.0
    weekly_rsi: float = 0.0
    sector: str = ""
    last_checked_at: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ShortPutPosition":
        known = {
            "underlying", "opt_tsym", "strike", "expiry", "lot_size", "tick_size",
            "lots", "target_qty", "filled_qty", "exit_filled_qty", "status",
            "entry_price", "exit_price", "entry_spot", "last_spot", "last_opt_ltp",
            "max_profit_pct", "est_margin_rs",
            "entry_time", "exit_time", "entry_order_id", "exit_order_id",
            "unresolved_order_id", "unresolved_order_side", "pending_exit_reason",
            "beta60", "ema20_high", "ema20_low", "ema200", "weekly_rsi",
            "sector", "last_checked_at",
        }
        extra = {k: v for k, v in data.items() if k not in known}
        return cls(
            underlying=str(data.get("underlying", "")).upper(),
            opt_tsym=str(data.get("opt_tsym", "")),
            strike=float(data.get("strike", 0.0) or 0.0),
            expiry=str(data.get("expiry", "")),
            lot_size=int(data.get("lot_size", 1) or 1),
            tick_size=float(data.get("tick_size", 0.05) or 0.05),
            lots=int(data.get("lots", 1) or 1),
            target_qty=int(data.get("target_qty", 0) or 0),
            filled_qty=int(data.get("filled_qty", 0) or 0),
            exit_filled_qty=int(data.get("exit_filled_qty", 0) or 0),
            status=str(data.get("status", "ENTERING")),
            entry_price=float(data.get("entry_price", 0.0) or 0.0),
            exit_price=float(data.get("exit_price", 0.0) or 0.0),
            entry_spot=float(data.get("entry_spot", 0.0) or 0.0),
            last_spot=float(data.get("last_spot", 0.0) or 0.0),
            last_opt_ltp=float(data.get("last_opt_ltp", 0.0) or 0.0),
            max_profit_pct=float(data.get("max_profit_pct", 0.0) or 0.0),
            est_margin_rs=float(data.get("est_margin_rs", 0.0) or 0.0),
            entry_time=str(data.get("entry_time", "")),
            exit_time=str(data.get("exit_time", "")),
            entry_order_id=str(data.get("entry_order_id", "")),
            exit_order_id=str(data.get("exit_order_id", "")),
            unresolved_order_id=str(data.get("unresolved_order_id", "")),
            unresolved_order_side=str(data.get("unresolved_order_side", "")),
            pending_exit_reason=str(data.get("pending_exit_reason", "")),
            beta60=float(data.get("beta60", 0.0) or 0.0),
            ema20_high=float(data.get("ema20_high", 0.0) or 0.0),
            ema20_low=float(data.get("ema20_low", 0.0) or 0.0),
            ema200=float(data.get("ema200", 0.0) or 0.0),
            weekly_rsi=float(data.get("weekly_rsi", 0.0) or 0.0),
            sector=str(data.get("sector", "")).upper(),
            last_checked_at=str(data.get("last_checked_at", "")),
            extra=extra,
        )

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        extra = out.pop("extra", {})
        out.update(extra)
        return out


@dataclass
class HbPutDeskState:
    """Lossless persisted multi-position desk state."""

    mode: str = ""
    last_entry_scan_date: str = ""
    positions: Dict[str, ShortPutPosition] = field(default_factory=dict)
    closed_trades: List[Dict[str, Any]] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HbPutDeskState":
        known = {"mode", "last_entry_scan_date", "positions", "closed_trades"}
        extra = {k: v for k, v in data.items() if k not in known}
        raw_pos = data.get("positions")
        positions: Dict[str, ShortPutPosition] = {}
        if isinstance(raw_pos, dict):
            for sym, pos_dict in raw_pos.items():
                if isinstance(pos_dict, dict):
                    positions[str(sym).upper()] = ShortPutPosition.from_dict(pos_dict)
        raw_closed = data.get("closed_trades")
        closed_list = list(raw_closed) if isinstance(raw_closed, list) else []
        return cls(
            mode=str(data.get("mode", "")),
            last_entry_scan_date=str(data.get("last_entry_scan_date", "")),
            positions=positions,
            closed_trades=closed_list,
            extra=extra,
        )

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        extra = out.pop("extra", {})
        out["positions"] = {sym: pos.to_dict() for sym, pos in self.positions.items()}
        out.update(extra)
        return out
