"""Unit tests for scripts/backtest_mcx_vol_regime.py (including §9.5 verification)."""
from __future__ import annotations

from datetime import date

from scripts.backtest_mcx_vol_regime import (
    compute_fill_price,
    compute_order_charges,
    is_us_dst,
    resolve_mcx_monthly_expiry,
)


def test_section_9_5_reference_accounting_crudeoil():
    # Entry BUY 2 lots @ Bid=148.00, Ask=150.00, lambda=1.0, tick=1.0, lot_size=100
    p_buy = compute_fill_price("BUY", bid=148.00, ask=150.00, tick_size=1.00, lots=2, lambda_vol=1.0)
    assert p_buy == 150.00
    c_buy = compute_order_charges("BUY", fill_price=p_buy, lot_size=100, lots=2)
    assert c_buy["turnover"] == 30000.00
    assert c_buy["brokerage"] == 20.00
    assert c_buy["stamp"] == 1.00
    assert c_buy["exch"] == 12.54
    assert c_buy["sebi"] == 0.03
    assert c_buy["gst"] == 5.86
    assert c_buy["total"] == 39.43

    # Exit SELL 2 lots @ Bid=179.00, Ask=181.00, lambda=1.0
    p_sell = compute_fill_price("SELL", bid=179.00, ask=181.00, tick_size=1.00, lots=2, lambda_vol=1.0)
    assert p_sell == 179.00
    c_sell = compute_order_charges("SELL", fill_price=p_sell, lot_size=100, lots=2)
    assert c_sell["turnover"] == 35800.00
    assert c_sell["ctt"] == 18.00
    assert c_sell["exch"] == 14.96
    assert c_sell["sebi"] == 0.04
    assert c_sell["gst"] == 6.30
    assert c_sell["total"] == 59.30

    gross = (p_sell - p_buy) * 100 * 2
    net = round(gross - (c_buy["total"] + c_sell["total"]), 2)
    assert net == 5701.27


def test_fill_price_impact_and_vol_multiplier():
    # 6 lots -> +1 tick impact; lambda_vol=1.5 -> 1.5 * (1.0 + 1.0) = +3.0 above mid(149) = 152.0
    p = compute_fill_price("BUY", bid=148.00, ask=150.00, tick_size=1.00, lots=6, lambda_vol=1.5)
    assert p == 152.00


def test_us_dst_and_expiry_rollover():
    assert is_us_dst(date(2026, 7, 15)) is True
    assert is_us_dst(date(2026, 11, 15)) is False
    # 2026-11-30 is last weekday of Nov 2026 -> 2026-11-27 has only 2 weekdays left -> rolls to Dec
    assert resolve_mcx_monthly_expiry(date(2026, 11, 27)) == date(2026, 12, 31)
    assert resolve_mcx_monthly_expiry(date(2026, 11, 10)) == date(2026, 11, 30)
