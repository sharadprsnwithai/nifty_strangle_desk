"""Unit tests for pure Telegram HTML message formatters (T7)."""
from __future__ import annotations

from datetime import date

from notifications.formatters import (
    format_daily_desk_plan,
    format_nifty_regime_classified,
    format_orb_entry,
    format_orb_exit,
    format_orb_skipped_event,
    format_state_fallback_warning,
    format_strangle_completed,
    format_strangle_decay_target,
    format_strangle_entry,
    format_strangle_error,
    format_strangle_portfolio_single_leg,
    format_strangle_skipped_event,
)


def test_daily_desk_plan_and_html_escaping():
    paused = format_daily_desk_plan(date(2026, 12, 3), 303.0, 220.0)
    assert "Daily Desk Plan" in paused
    assert "303.0 pts" in paused
    assert "Desk 1 (Strangle):</b> PAUSED" in paused

    active = format_daily_desk_plan(date(2026, 12, 3), 180.0, 220.0)
    assert "Desk 1 (Strangle):</b> ACTIVE" in active

    escaped_event = format_strangle_skipped_event("RBI <MPC> & Policy")
    assert "RBI &lt;MPC&gt; &amp; Policy" in escaped_event

    escaped_err = format_strangle_error("<bad> & tag")
    assert "&lt;bad&gt; &amp; tag" in escaped_err

    warn = format_state_fallback_warning("/ro/trades.json", PermissionError("ro"), "/tmp/trades.json")
    assert "/ro/trades.json" in warn
    assert "/tmp/trades.json" in warn


def test_strangle_and_orb_trade_formatters():
    entry_msg = format_strangle_entry(
        mode="PAPER",
        underlying="NIFTY",
        expiry="2026-12-10",
        total_qty=130,
        total_lots=2,
        order_type="LIMIT",
        limit_buffer_pct=0.05,
        ce_symbol="NIFTY26DEC25500CE",
        ce_price=40.0,
        ce_tgt=8.0,
        pe_symbol="NIFTY26DEC24500PE",
        pe_price=38.0,
        pe_tgt=7.6,
        exit_rule_desc="Single-Leg 70% SL",
    )
    assert "NIFTY26DEC25500CE" in entry_msg
    assert "NIFTY26DEC24500PE" in entry_msg

    decay_msg = format_strangle_decay_target("CE", "NIFTY26DEC25500CE", 5.0, 8.0, 2275.0, 2275.0)
    assert "DECAY TARGET REACHED" in decay_msg
    assert "₹+2,275.00" in decay_msg

    sl_10k = format_strangle_portfolio_single_leg(
        -10500.0, 10000.0, "CE", 120.0, -5200.0, "PE", 35.0, -5200.0
    )
    assert "PORTFOLIO 10K THRESHOLD HIT" in sl_10k

    done_msg = format_strangle_completed("DECAY_TARGET", 1500.0, "TIME_EXIT", 500.0, 2000.0)
    assert "Total Day Realized P&L" in done_msg

    assert "RBI &amp; Budget" in format_orb_skipped_event("RBI & Budget")
    orb_entry = format_orb_entry(
        mode="LIVE", direction="BEAR", symbol="NIFTY26DEC25750CE", filled_qty=130,
        fill_px=100.0, distance=50.0, spot=25600.0, orb_low=25620.0, orb_high=25700.0,
        adx14=24.5, rsi5=42.0, rsi15=48.0,
    )
    assert "ENTRY BEAR" in orb_entry
    orb_exit = format_orb_exit("LIVE", "TARGET_DECAY", "NIFTY26DEC25750CE", 130, 50.0, 100.0, 6500.0)
    assert "₹+6,500.00" in orb_exit

    regime_msg = format_nifty_regime_classified(
        regime="DIRECTIONAL", direction="BULLISH", conviction="HIGH",
        confidence=0.85, source="OPENING_RANGE_V1", range_pct=0.72,
        india_vix=14.1, rationale="ADX > 20 & <br> test",
    )
    assert "DIRECTIONAL" in regime_msg
    assert "&lt;br&gt;" in regime_msg
