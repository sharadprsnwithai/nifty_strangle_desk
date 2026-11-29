"""Consensus engine (Technical owns horizon; Gemini votes on direction + veto) and verdict CSV logger."""
from __future__ import annotations

import csv
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

logger = logging.getLogger("strategy.mcx_desk.consensus")

from strategy.mcx_desk.models import CONVICTION_ORDER, ConsensusSignal, GatewayVerdict


class ConsensusEngine:
    def __init__(
        self,
        min_tech_confidence: float = 0.65,
        min_llm_conviction: str = "MEDIUM",
        llm_can_downgrade_horizon: bool = True,
    ) -> None:
        self.min_tech_confidence = min_tech_confidence
        self.min_llm_conviction = min_llm_conviction.upper()
        self.llm_can_downgrade_horizon = llm_can_downgrade_horizon

    def evaluate(
        self,
        symbol: str,
        bucket: str,
        tech: GatewayVerdict,
        llm: GatewayVerdict,
        now: datetime,
        blackout_active: bool = False,
        iv_ok: bool = True,
        shadow_verdicts: Optional[List[GatewayVerdict]] = None,
        evaluation_id: Optional[str] = None,
    ) -> Tuple[Optional[ConsensusSignal], str]:
        if blackout_active:
            return None, "EVENT_BLACKOUT"
        if not iv_ok:
            return None, "IV_FILTER"
        if tech.is_expired(now) or llm.is_expired(now):
            return None, "STALE_VERDICT"
        if tech.direction == "NEUTRAL" or tech.horizon == "NONE" or llm.direction == "NEUTRAL":
            return None, "NEUTRAL_GATEWAY"
        if tech.confidence < self.min_tech_confidence:
            return None, "LOW_CONFIDENCE"
        if llm.veto:
            return None, "LLM_VETO"
        if tech.direction != llm.direction:
            return None, "DIRECTION_MISMATCH"

        llm_conv = CONVICTION_ORDER.get(llm.conviction or "LOW", 0)
        min_conv = CONVICTION_ORDER.get(self.min_llm_conviction, 2)
        if llm_conv < min_conv:
            return None, "LOW_CONVICTION"

        horizon = tech.horizon
        if self.llm_can_downgrade_horizon and horizon == "POSITIONAL" and llm.horizon == "INTRADAY":
            horizon = "INTRADAY"

        eid = evaluation_id or tech.evaluation_id or uuid.uuid4().hex[:12]
        return (
            ConsensusSignal(
                evaluation_id=eid,
                symbol=symbol.upper(),
                bucket=bucket,
                direction=tech.direction,
                horizon=horizon,
                combined_confidence=tech.confidence,
                verdicts=[tech, llm],
                shadow_verdicts=list(shadow_verdicts or []),
            ),
            "PASS",
        )


VERDICT_COLUMNS = [
    "timestamp",
    "evaluation_id",
    "symbol",
    "status",
    "reason",
    "tech_direction",
    "tech_horizon",
    "tech_confidence",
    "llm_direction",
    "llm_conviction",
    "llm_veto",
    "llm_error_code",
    "futures_price",
    "atr",
    "iv_percentile",
    "iv_mode",
    "blackout",
    "tech_hash",
    "llm_hash",
]


def log_verdict_csv(
    path: str | Path,
    evaluation_id: str,
    symbol: str,
    tech: GatewayVerdict,
    llm: GatewayVerdict,
    status: str,
    reason: str,
    futures_price: float,
    atr: float,
    iv_percentile: Optional[float],
    iv_mode: str,
    blackout: bool,
) -> Path:
    p = Path(path)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        write_header = not p.exists() or p.stat().st_size == 0
        row = {
            "timestamp": tech.generated_at.isoformat(),
            "evaluation_id": evaluation_id,
            "symbol": symbol.upper(),
            "status": status,
            "reason": reason,
            "tech_direction": tech.direction,
            "tech_horizon": tech.horizon,
            "tech_confidence": tech.confidence,
            "llm_direction": llm.direction,
            "llm_conviction": llm.conviction or "",
            "llm_veto": llm.veto,
            "llm_error_code": llm.error_code or "",
            "futures_price": futures_price,
            "atr": atr,
            "iv_percentile": "" if iv_percentile is None else round(iv_percentile, 2),
            "iv_mode": iv_mode,
            "blackout": blackout,
            "tech_hash": tech.inputs_hash,
            "llm_hash": llm.inputs_hash,
        }
        with open(p, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=VERDICT_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
    except Exception as e:
        logger.warning("Failed to write verdict log to %s: %s", p, e)
    return p
