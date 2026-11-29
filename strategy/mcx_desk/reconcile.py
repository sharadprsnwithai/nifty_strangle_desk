"""60s LIVE broker reconciliation against kite.positions()['net']."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from strategy.mcx_desk.models import McxPosition


@dataclass
class ReconcileResult:
    ok: bool
    halt_entries: bool = False
    issues: List[str] = field(default_factory=list)


def reconcile_positions(
    state_positions: List[McxPosition],
    broker_net_positions: List[dict],
) -> ReconcileResult:
    mcx_broker: Dict[str, dict] = {
        str(p["tradingsymbol"]): p
        for p in broker_net_positions
        if p.get("exchange") == "MCX" and int(p.get("quantity") or 0) != 0
    }

    expected_legs: Dict[str, int] = {}
    issues: List[str] = []

    for pos in state_positions:
        if pos.status != "OPEN":
            continue
        s_sym = pos.short_leg.tradingsymbol
        expected_legs[s_sym] = expected_legs.get(s_sym, 0) - pos.short_leg.quantity
        if pos.hedge_leg is not None:
            h_sym = pos.hedge_leg.tradingsymbol
            expected_legs[h_sym] = expected_legs.get(h_sym, 0) + pos.hedge_leg.quantity

        s_broker_qty = int(mcx_broker.get(s_sym, {}).get("quantity", 0))
        h_broker_qty = int(mcx_broker.get(pos.hedge_leg.tradingsymbol, {}).get("quantity", 0)) if pos.hedge_leg else 0

        if s_broker_qty == 0 and h_broker_qty == 0:
            pos.status = "CLOSED_EXTERNALLY"
            pos.exit_reason = "CLOSED_EXTERNALLY"
            issues.append(f"MISSING_AT_BROKER:{pos.position_id}")
        elif s_broker_qty != -pos.short_leg.quantity or (pos.hedge_leg is not None and h_broker_qty != pos.hedge_leg.quantity):
            issues.append(f"QTY_MISMATCH:{pos.position_id}")

    for sym in mcx_broker:
        if sym not in expected_legs:
            issues.append(f"UNKNOWN_BROKER_POSITION:{sym}")

    if issues:
        return ReconcileResult(ok=False, halt_entries=True, issues=issues)
    return ReconcileResult(ok=True)
