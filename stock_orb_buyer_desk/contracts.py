"""Monthly expiry resolution and 4-ITM stock option contract selection."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

_IST = ZoneInfo("Asia/Kolkata")
_OPTION_TYPES = frozenset({"CE", "PE"})
_ITM_STEP_SIGN: Dict[str, int] = {"CE": -1, "PE": 1}


@dataclass(frozen=True)
class OptionContractSpec:
    """Resolved NFO option contract metadata for order sizing and execution."""

    symbol: str
    strike: float
    expiry: date
    lot_size: int
    tick_size: float


def _parse_expiry(raw: Any) -> Optional[date]:
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    if isinstance(raw, str):
        cleaned = raw.strip()
        if len(cleaned) >= 10:
            try:
                return date.fromisoformat(cleaned[:10])
            except ValueError:
                return None
    return None


def _resolve_ref_date(today_date: Optional[date]) -> date:
    if today_date is None:
        return datetime.now(_IST).date()
    if isinstance(today_date, datetime):
        return today_date.date()
    return today_date


def _normalize_underlying(underlying: str) -> str:
    return underlying.split(":")[-1].strip().upper()


def _normalize_opt_type(opt_type: str) -> str:
    norm = opt_type.strip().upper()
    if norm not in _OPTION_TYPES:
        raise ValueError(f"Unsupported option type {opt_type!r}; expected 'CE' or 'PE'.")
    return norm


def _strike_ladder_for_expiry(
    instruments: Sequence[Mapping[str, Any]],
    underlying_norm: str,
    opt_norm: str,
    target_expiry: date,
) -> Tuple[List[float], Dict[float, Mapping[str, Any]]]:
    by_strike: Dict[float, Mapping[str, Any]] = {}
    for inst in instruments:
        if str(inst.get("name", "")).strip().upper() != underlying_norm:
            continue
        if str(inst.get("instrument_type", "")).strip().upper() != opt_norm:
            continue
        if _parse_expiry(inst.get("expiry")) != target_expiry:
            continue
        raw_strike = inst.get("strike")
        if raw_strike is None:
            continue
        try:
            strike = float(raw_strike)
        except (TypeError, ValueError):
            continue
        if strike not in by_strike or not by_strike[strike].get("tradingsymbol"):
            by_strike[strike] = inst
    return sorted(by_strike), by_strike


def _select_itm_strike(
    strikes: Sequence[float],
    spot: float,
    opt_norm: str,
    itm_depth: int,
) -> Optional[float]:
    if not strikes or itm_depth < 0:
        return None
    atm_idx = min(range(len(strikes)), key=lambda i: (abs(strikes[i] - spot), strikes[i]))
    target_idx = atm_idx + _ITM_STEP_SIGN[opt_norm] * itm_depth
    if target_idx < 0 or target_idx >= len(strikes):
        return None
    return strikes[target_idx]


def resolve_stock_monthly_expiry(
    instruments: Sequence[Mapping[str, Any]],
    underlying: str,
    today_date: date,
    skip_0_1_dte: bool = False,
) -> date:
    """Return the nearest eligible monthly option expiry for a stock underlying.

    When ``skip_0_1_dte`` is True, expiries with 0 or 1 calendar day remaining
    relative to ``today_date`` are skipped in favor of the next monthly expiry.
    """
    underlying_norm = _normalize_underlying(underlying)
    if not underlying_norm:
        raise ValueError("Underlying symbol must be non-empty.")

    ref_date = _resolve_ref_date(today_date)
    min_dte = 2 if skip_0_1_dte else 0
    expiries = sorted(
        {
            exp
            for inst in instruments
            if str(inst.get("name", "")).strip().upper() == underlying_norm
            and str(inst.get("instrument_type", "")).strip().upper() in _OPTION_TYPES
            and (exp := _parse_expiry(inst.get("expiry"))) is not None
            and (exp - ref_date).days >= min_dte
        }
    )
    if not expiries:
        raise ValueError(
            f"No eligible monthly expiry found for {underlying_norm} "
            f"(today={ref_date}, skip_0_1_dte={skip_0_1_dte})."
        )
    return expiries[0]


def has_itm_depth(
    instruments: Sequence[Mapping[str, Any]],
    underlying: str,
    spot: float,
    today_date: Optional[date] = None,
    skip_0_1_dte: bool = False,
    itm_depth: int = 4,
) -> bool:
    """Return True iff both CE and PE ladders have at least ``itm_depth`` ITM strikes."""
    underlying_norm = _normalize_underlying(underlying)
    if not underlying_norm or spot <= 0 or itm_depth < 0:
        return False

    ref_date = _resolve_ref_date(today_date)
    try:
        target_expiry = resolve_stock_monthly_expiry(
            instruments,
            underlying_norm,
            ref_date,
            skip_0_1_dte=skip_0_1_dte,
        )
    except ValueError:
        return False

    for opt_norm in ("CE", "PE"):
        strikes, _ = _strike_ladder_for_expiry(instruments, underlying_norm, opt_norm, target_expiry)
        if _select_itm_strike(strikes, spot, opt_norm, itm_depth) is None:
            return False
    return True


def resolve_4itm_option_contract(
    instruments: Sequence[Mapping[str, Any]],
    underlying: str,
    spot: float,
    opt_type: str,
    today_date: Optional[date] = None,
    skip_0_1_dte: bool = False,
    itm_depth: int = 4,
) -> OptionContractSpec:
    """Select the ``itm_depth``-ITM option contract on the active monthly expiry."""
    if itm_depth < 0:
        raise ValueError(f"itm_depth must be non-negative, got {itm_depth}.")
    if spot <= 0:
        raise ValueError(f"Spot price must be positive, got {spot}.")

    underlying_norm = _normalize_underlying(underlying)
    opt_norm = _normalize_opt_type(opt_type)
    ref_date = _resolve_ref_date(today_date)
    target_expiry = resolve_stock_monthly_expiry(
        instruments,
        underlying_norm,
        ref_date,
        skip_0_1_dte=skip_0_1_dte,
    )
    strikes, by_strike = _strike_ladder_for_expiry(
        instruments,
        underlying_norm,
        opt_norm,
        target_expiry,
    )
    if not strikes:
        raise ValueError(
            f"No {itm_depth}-ITM {opt_norm} strikes found for {underlying_norm} on {target_expiry}."
        )

    strike = _select_itm_strike(strikes, spot, opt_norm, itm_depth)
    if strike is None:
        raise ValueError(
            f"Insufficient strikes for {itm_depth}-ITM {opt_norm} on {underlying_norm} "
            f"(expiry={target_expiry}, spot={spot}, available={len(strikes)})."
        )

    inst = by_strike[strike]
    tradingsymbol = str(inst.get("tradingsymbol") or "").strip()
    if not tradingsymbol:
        raise ValueError(
            f"Missing tradingsymbol for {underlying_norm} {strike} {opt_norm} on {target_expiry}."
        )
    symbol = tradingsymbol if tradingsymbol.startswith("NFO:") else f"NFO:{tradingsymbol}"
    raw_lot = inst.get("lot_size")
    lot_size = int(raw_lot) if raw_lot not in (None, 0, "") else 1
    raw_tick = inst.get("tick_size")
    tick_size = float(raw_tick) if raw_tick not in (None, 0, 0.0, "") else 0.05

    return OptionContractSpec(
        symbol=symbol,
        strike=float(strike),
        expiry=target_expiry,
        lot_size=lot_size,
        tick_size=tick_size,
    )
