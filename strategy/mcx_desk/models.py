"""Typed contracts and serializable state models for the MCX desk."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Literal, Optional

SCHEMA_VERSION = 1

Direction = Literal["BULLISH", "BEARISH", "NEUTRAL"]
Horizon = Literal["INTRADAY", "POSITIONAL", "NONE"]
Conviction = Literal["LOW", "MEDIUM", "HIGH"]

CONVICTION_ORDER = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}


def _ensure_tz_aware(dt: datetime, field_name: str) -> None:
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")


@dataclass(frozen=True)
class GatewayVerdict:
    gateway_name: str
    direction: Direction
    horizon: Horizon
    confidence: float
    conviction: Optional[Conviction]
    veto: bool
    veto_reason: Optional[str]
    rationale: str
    generated_at: datetime
    expires_at: datetime
    inputs_hash: str
    error_code: Optional[str] = None
    evaluation_id: str = ""

    def __post_init__(self) -> None:
        _ensure_tz_aware(self.generated_at, "generated_at")
        _ensure_tz_aware(self.expires_at, "expires_at")

    def is_expired(self, now: datetime) -> bool:
        _ensure_tz_aware(now, "now")
        return now >= self.expires_at


@dataclass(frozen=True)
class ConsensusSignal:
    evaluation_id: str
    symbol: str
    bucket: str
    direction: Literal["BULLISH", "BEARISH"]
    horizon: Literal["INTRADAY", "POSITIONAL"]
    combined_confidence: float
    verdicts: list[GatewayVerdict]
    shadow_verdicts: list[GatewayVerdict] = field(default_factory=list)


@dataclass
class TradeLeg:
    tradingsymbol: str
    exchange: str
    side: Literal["BUY", "SELL"]
    option_type: Literal["CE", "PE"]
    strike: float
    lots: int
    quantity: int
    entry_price_pts: float
    tick_size: float
    order_id: Optional[str] = None
    exit_price_pts: Optional[float] = None
    exit_order_id: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TradeLeg":
        return cls(**data)


@dataclass
class McxPosition:
    position_id: str
    evaluation_id: str
    symbol: str
    bucket: str
    direction: Literal["BULLISH", "BEARISH"]
    horizon: Literal["INTRADAY", "POSITIONAL"]
    product: Literal["MIS", "NRML"]
    underlying_future: str
    expiry_date: str
    entry_time: str
    net_credit_pts: float
    spread_width_pts: float
    rupees_per_point: float
    short_leg: TradeLeg
    hedge_leg: Optional[TradeLeg]
    stop_cost_pts: float
    target_cost_pts: float
    invalidation_level_pts: float
    trailed_to_lock: bool = False
    stop_confirm_count: int = 0
    status: Literal["OPEN", "CLOSED", "CLOSED_EXTERNALLY", "EXIT_FAILED"] = "OPEN"
    exit_time: Optional[str] = None
    exit_reason: Optional[str] = None
    realized_pnl_inr: float = 0.0
    gross_pnl_inr: float = 0.0
    costs_inr: float = 0.0
    slippage_inr: float = 0.0
    mae_inr: float = 0.0
    mfe_inr: float = 0.0
    technical_rationale: str = ""
    llm_rationale: str = ""
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["short_leg"] = self.short_leg.to_dict()
        d["hedge_leg"] = self.hedge_leg.to_dict() if self.hedge_leg else None
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "McxPosition":
        payload = dict(data)
        payload["short_leg"] = TradeLeg.from_dict(payload["short_leg"])
        if payload.get("hedge_leg") is not None:
            payload["hedge_leg"] = TradeLeg.from_dict(payload["hedge_leg"])
        payload.setdefault("schema_version", SCHEMA_VERSION)
        return cls(**payload)
