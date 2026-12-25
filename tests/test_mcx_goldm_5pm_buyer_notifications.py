from notifications.formatters import (
    format_mcx_5pm_entry,
    format_mcx_5pm_error,
    format_mcx_5pm_exit,
    format_mcx_5pm_partial,
    format_mcx_5pm_reconciled,
    format_mcx_5pm_unresolved,
)
from strategy.logger import ACTIVE_LOG_NAMES


def test_mcx_5pm_formatters_render_and_escape_html() -> None:
    ent = format_mcx_5pm_entry("LIVE", "MCX:GOLDM27JAN130000CE", "BULL", 2, 2000.0, 2200.0, 130120.0, 32, "TP123")
    assert "[MCX-5PM-LIVE]" in ent
    assert "GOLDM27JAN130000CE" in ent
    assert "TP123" in ent

    ext = format_mcx_5pm_exit("PAPER", "TP_TARGET", "MCX:GOLDM27JAN130000CE", 2, 2000.0, 2200.0, 3750.0, 250.0)
    assert "TP_TARGET" in ext
    assert "+3,750.00" in ext

    part = format_mcx_5pm_partial("LIVE", "MCX:GOLDM27JAN130000CE", 2, 1, 2000.0)
    assert "1/2" in part

    unres = format_mcx_5pm_unresolved("LIVE", "MCX:GOLDM27JAN130000CE", "ENTRY", "OID1", "status<OPEN>")
    assert "&lt;OPEN&gt;" in unres

    rec = format_mcx_5pm_reconciled("MCX:GOLDM27JAN130000CE", 2, 0, "reset to IDLE")
    assert "2 → 0" in rec

    err = format_mcx_5pm_error("bad <xml> error")
    assert "&lt;xml&gt;" in err


def test_mcx_5pm_formatters_edge_cases_and_full_escaping() -> None:
    ent_no_tp = format_mcx_5pm_entry("<M>", "<SYM>", "<DIR>", 1, 100.0, 110.0, 90000.0, 5)
    assert "TP Order:" not in ent_no_tp
    assert "&lt;M&gt;" in ent_no_tp
    assert "&lt;SYM&gt;" in ent_no_tp
    assert "&lt;DIR&gt;" in ent_no_tp

    ext_loss = format_mcx_5pm_exit("<M>", "<R>", "<S>", 1, 200.0, 150.0, -500.0, 25.0)
    assert ext_loss.startswith("❌")
    assert "&lt;M&gt;" in ext_loss
    assert "&lt;R&gt;" in ext_loss
    assert "&lt;S&gt;" in ext_loss
    assert "-500.00" in ext_loss

    part = format_mcx_5pm_partial("<M>", "<S>", 3, 1, 150.0)
    assert "&lt;M&gt;" in part
    assert "&lt;S&gt;" in part

    unres = format_mcx_5pm_unresolved("<M>", "<S>", "<SIDE>", "<OID>", "<D>")
    for escaped in ("&lt;M&gt;", "&lt;S&gt;", "&lt;SIDE&gt;", "&lt;OID&gt;", "&lt;D&gt;"):
        assert escaped in unres

    rec = format_mcx_5pm_reconciled("<S>", 1, 0, "<NOTE>")
    assert "&lt;S&gt;" in rec
    assert "&lt;NOTE&gt;" in rec


def test_active_log_names_includes_mcx_5pm_buyer_log() -> None:
    assert "mcx_goldm_5pm_buyer_desk.log" in ACTIVE_LOG_NAMES
