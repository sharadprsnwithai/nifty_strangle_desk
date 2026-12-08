"""Tests for monthly expiry resolution and 4-ITM stock option contract selection."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import date, datetime
from typing import Any, Dict, List

import pytest

from stock_orb_buyer_desk.contracts import (
    OptionContractSpec,
    has_itm_depth,
    resolve_4itm_option_contract,
    resolve_stock_monthly_expiry,
)


def _make_chain(
    underlying: str,
    expiry: Any,
    strikes: List[float],
    lot_size: int = 550,
    tick_size: float = 0.05,
    opt_types: tuple[str, ...] = ("CE", "PE"),
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for s in strikes:
        for opt in opt_types:
            rows.append(
                {
                    "name": underlying,
                    "instrument_type": opt,
                    "expiry": expiry,
                    "strike": s,
                    "tradingsymbol": f"{underlying}26DEC{int(s)}{opt}",
                    "lot_size": lot_size,
                    "tick_size": tick_size,
                }
            )
    return rows


def test_resolve_4itm_ce_and_pe_selects_four_steps_in_the_money() -> None:
    strikes = [700.0, 720.0, 740.0, 760.0, 780.0, 800.0, 820.0, 840.0, 860.0, 880.0, 900.0]
    instruments = _make_chain("TATAMOTORS", "2026-12-31", strikes, lot_size=550)

    ce = resolve_4itm_option_contract(
        instruments,
        "TATAMOTORS",
        spot=802.0,
        opt_type="CE",
        today_date=date(2026, 12, 8),
    )
    assert isinstance(ce, OptionContractSpec)
    assert ce.strike == 720.0  # ATM=800 -> 4 ITM CE = 720
    assert ce.symbol == "NFO:TATAMOTORS26DEC720CE"
    assert ce.expiry == date(2026, 12, 31)
    assert ce.lot_size == 550
    assert ce.tick_size == 0.05

    pe = resolve_4itm_option_contract(
        instruments,
        "TATAMOTORS",
        spot=802.0,
        opt_type="PE",
        today_date=date(2026, 12, 8),
    )
    assert pe.strike == 880.0  # ATM=800 -> 4 ITM PE = 880
    assert pe.symbol == "NFO:TATAMOTORS26DEC880PE"
    assert pe.expiry == date(2026, 12, 31)


def test_resolve_monthly_expiry_skips_0_1_dte_when_enabled() -> None:
    instruments = (
        _make_chain("RELIANCE", "2026-12-31", [1200.0, 1250.0, 1300.0])
        + _make_chain("RELIANCE", "2027-01-28", [1200.0, 1250.0, 1300.0])
    )
    assert (
        resolve_stock_monthly_expiry(instruments, "RELIANCE", date(2026, 12, 30), skip_0_1_dte=False)
        == date(2026, 12, 31)
    )
    assert (
        resolve_stock_monthly_expiry(instruments, "RELIANCE", date(2026, 12, 30), skip_0_1_dte=True)
        == date(2027, 1, 28)
    )
    # 0 DTE also skipped when skip_0_1_dte=True
    assert (
        resolve_stock_monthly_expiry(instruments, "RELIANCE", date(2026, 12, 31), skip_0_1_dte=True)
        == date(2027, 1, 28)
    )
    # 2 DTE is kept even when skip_0_1_dte=True
    assert (
        resolve_stock_monthly_expiry(instruments, "RELIANCE", date(2026, 12, 29), skip_0_1_dte=True)
        == date(2026, 12, 31)
    )


def test_resolve_4itm_raises_when_insufficient_itm_strikes() -> None:
    instruments = _make_chain("HAL", "2026-12-31", [4000.0, 4100.0, 4200.0, 4300.0])
    with pytest.raises(ValueError, match="4-ITM"):
        resolve_4itm_option_contract(
            instruments,
            "HAL",
            spot=4100.0,
            opt_type="CE",
            today_date=date(2026, 12, 8),
        )
    with pytest.raises(ValueError, match="4-ITM"):
        resolve_4itm_option_contract(
            instruments,
            "HAL",
            spot=4100.0,
            opt_type="PE",
            today_date=date(2026, 12, 8),
        )


def test_has_itm_depth_checks_both_ce_and_pe_ladders() -> None:
    # 9 strikes centered around 800 -> ATM=800 has 4 strikes below (720..780) and 4 above (820..880)
    full_strikes = [720.0, 740.0, 760.0, 780.0, 800.0, 820.0, 840.0, 860.0, 880.0]
    full_chain = _make_chain("INFY", date(2026, 12, 31), full_strikes)
    assert has_itm_depth(full_chain, "INFY", spot=800.0, today_date=date(2026, 12, 8)) is True

    # Missing highest PE ITM strike (only 3 strikes above 800)
    pe_short = _make_chain("INFY", date(2026, 12, 31), [720.0, 740.0, 760.0, 780.0, 800.0, 820.0, 840.0, 860.0])
    assert has_itm_depth(pe_short, "INFY", spot=800.0, today_date=date(2026, 12, 8)) is False

    # Missing CE ladder altogether on target expiry
    pe_only = _make_chain("INFY", date(2026, 12, 31), full_strikes, opt_types=("PE",))
    assert has_itm_depth(pe_only, "INFY", spot=800.0, today_date=date(2026, 12, 8)) is False

    # Missing expiry when skip_0_1_dte filters out the only expiry
    assert (
        has_itm_depth(
            full_chain,
            "INFY",
            spot=800.0,
            today_date=date(2026, 12, 30),
            skip_0_1_dte=True,
        )
        is False
    )

    # Unknown underlying returns False cleanly
    assert has_itm_depth(full_chain, "UNKNOWN", spot=800.0, today_date=date(2026, 12, 8)) is False


def test_atm_tie_breaker_prefers_lower_strike_and_handles_expiry_types() -> None:
    # Unsorted strikes, datetime expiry, lowercase/whitespace inputs, and exact midpoint spot=750
    strikes = [900.0, 850.0, 800.0, 700.0, 650.0, 600.0, 550.0, 500.0, 950.0, 1000.0]
    instruments = _make_chain("SBIN", datetime(2026, 12, 31, 15, 30), strikes, lot_size=0, tick_size=0.0)
    # Add FUT row to ensure non-option rows are ignored
    instruments.append(
        {
            "name": "SBIN",
            "instrument_type": "FUT",
            "expiry": date(2026, 12, 24),
            "strike": 0.0,
            "tradingsymbol": "SBIN26DECFUT",
        }
    )

    # Midpoint between 700 and 800 -> tie-breaker picks lower strike 700 as ATM
    ce = resolve_4itm_option_contract(
        instruments,
        " sbin ",
        spot=750.0,
        opt_type="ce",
        today_date=date(2026, 12, 8),
    )
    assert ce.strike == 500.0  # ATM=700 (idx 4) -> 4 steps lower = 500 (idx 0)
    assert ce.lot_size == 1
    assert ce.tick_size == 0.05
    assert ce.expiry == date(2026, 12, 31)

    with pytest.raises(FrozenInstanceError):
        ce.strike = 550.0  # type: ignore[misc]


def test_validation_errors_on_bad_inputs_and_missing_expiry() -> None:
    instruments = _make_chain("TCS", "2026-12-31", [3800.0, 3900.0, 4000.0])

    with pytest.raises(ValueError, match="expiry"):
        resolve_stock_monthly_expiry(instruments, "TCS", date(2027, 1, 1))

    with pytest.raises(ValueError, match="expiry"):
        resolve_stock_monthly_expiry(instruments, "TCS", date(2026, 12, 30), skip_0_1_dte=True)

    with pytest.raises(ValueError, match="option type"):
        resolve_4itm_option_contract(instruments, "TCS", spot=3900.0, opt_type="FUT", today_date=date(2026, 12, 8))

    with pytest.raises(ValueError, match="positive"):
        resolve_4itm_option_contract(instruments, "TCS", spot=0.0, opt_type="CE", today_date=date(2026, 12, 8))
