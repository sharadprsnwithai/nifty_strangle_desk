"""MCX commodity spec loading and instrument-dump validation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List

ENERGY_SYMBOLS = {"CRUDEOIL", "CRUDEOILM", "NATURALGAS", "NATGASMINI"}
PRECIOUS_SYMBOLS = {"GOLD", "GOLDM", "SILVER", "SILVERM"}

# Expected lot_size (Zerodha Kite uses lot_size=1 for all MCX commodity options and futures,
# while exchange contract units are 10 barrels, 250 mmBtu, 100g, 5kg, etc.)
EXPECTED_LOT_SIZES: Dict[str, set[int]] = {
    "CRUDEOIL": {1, 100},
    "CRUDEOILM": {1, 10},
    "NATURALGAS": {1, 1250},
    "NATGASMINI": {1, 250},
    "GOLD": {1, 1000},
    "GOLDM": {1, 100},
    "SILVER": {1, 30},
    "SILVERM": {1, 5},
    "SILVERMIC": {1},
}

DEFAULT_RUPEES_PER_POINT: Dict[str, float] = {
    "CRUDEOIL": 100.0,
    "CRUDEOILM": 10.0,
    "NATURALGAS": 1250.0,
    "NATGASMINI": 250.0,
    "GOLD": 100.0,
    "GOLDM": 10.0,
    "SILVER": 30.0,
    "SILVERM": 5.0,
    "SILVERMIC": 1.0,
}

QUOTE_UNIT_DIVISOR: Dict[str, float] = {
    "GOLDM": 10.0,  # 100g lot, quoted per 10g
}


class SpecMismatch(RuntimeError):
    """Raised when live Kite instrument dump disagrees with documented contract specs."""


@dataclass(frozen=True)
class CommoditySpec:
    symbol: str
    bucket: str
    lot_size: int
    rupees_per_point: float
    tick_size: float
    strike_step: float
    mis_allowed: bool
    allow_naked: bool = True
    intraday_enabled: bool = True
    max_lots: int = 1
    intraday_wing_strikes: int = 2
    positional_wing_strikes: int = 3
    min_oi: int = 100
    min_volume: int = 20
    max_spread_pct: float = 0.03
    spread_tick_floor: int = 2
    max_slippage_pct: float = 0.015
    entry_start_ist: str = "17:00"
    entry_end_ist: str = "22:00"


def rupees_per_point(name: str, lot_size: int) -> float:
    name_u = name.upper()
    if lot_size == 1:
        return DEFAULT_RUPEES_PER_POINT.get(name_u, 1.0)
    divisor = QUOTE_UNIT_DIVISOR.get(name_u, 1.0)
    return float(lot_size) / divisor


def load_specs(instruments: Iterable[dict], watchlist: List[str]) -> Dict[str, CommoditySpec]:
    by_name: Dict[str, list[dict]] = {}
    for row in instruments:
        if row.get("instrument_type") not in ("CE", "PE"):
            continue
        name = str(row.get("name", "")).upper()
        if name in watchlist:
            by_name.setdefault(name, []).append(row)

    specs: Dict[str, CommoditySpec] = {}
    for sym in watchlist:
        sym_u = sym.upper()
        rows = by_name.get(sym_u, [])
        if not rows:
            raise SpecMismatch(f"No MCX option instruments found for {sym_u}")

        lot_sizes = {int(r["lot_size"]) for r in rows if r.get("lot_size")}
        if len(lot_sizes) != 1:
            raise SpecMismatch(f"Ambiguous lot_size for {sym_u}: {lot_sizes}")
        lot_size = next(iter(lot_sizes))

        valid_lots = EXPECTED_LOT_SIZES.get(sym_u, {1})
        if lot_size not in valid_lots:
            raise SpecMismatch(f"Lot size mismatch for {sym_u}: dump={lot_size}, expected one of {valid_lots}")

        tick_size = float(rows[0].get("tick_size") or 0.05)
        strikes = sorted({float(r["strike"]) for r in rows if r.get("strike") is not None})
        diffs = [round(b - a, 6) for a, b in zip(strikes, strikes[1:]) if b > a]
        strike_step = min(diffs) if diffs else 0.0

        is_energy = sym_u in ENERGY_SYMBOLS
        bucket = "ENERGY" if is_energy else ("PRECIOUS" if sym_u in PRECIOUS_SYMBOLS else "OTHER")
        allow_naked = sym_u not in ("NATURALGAS", "NATGASMINI") and is_energy

        specs[sym_u] = CommoditySpec(
            symbol=sym_u,
            bucket=bucket,
            lot_size=lot_size,
            rupees_per_point=rupees_per_point(sym_u, lot_size),
            tick_size=tick_size,
            strike_step=strike_step,
            mis_allowed=is_energy,
            allow_naked=allow_naked,
            intraday_enabled=is_energy,
        )
    return specs
