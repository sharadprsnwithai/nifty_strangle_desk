"""Pure Telegram HTML message formatters for the Stock ORB 4-ITM Option Buyer Desk."""

from __future__ import annotations

import html

from stock_orb_buyer_desk.models import UniverseSnapshot


def format_universe_refreshed(snapshot: UniverseSnapshot) -> str:
    """Format an HTML Telegram summary after refreshing the high-beta F&O universe."""
    lines = [
        "🔄 <b>[Stock ORB Universe Refreshed]</b>",
        (
            f"Benchmark: <code>{html.escape(snapshot.benchmark)}</code> | "
            f"Lookback: {snapshot.lookback_days}d | "
            f"Min Turnover: ₹{snapshot.min_turnover_cr:,.0f} Cr"
        ),
        f"Universe: <b>{len(snapshot.stocks)}</b> stocks (Top {snapshot.top_n})",
    ]
    if snapshot.stocks:
        preview = ", ".join(
            f"{html.escape(entry.symbol)} ({entry.beta:.2f})"
            for entry in snapshot.stocks[:5]
        )
        lines.append(f"Top Beta: {preview}")
    return "\n".join(lines)


def format_stock_orb_skipped_event(event_name: str) -> str:
    """Format an HTML alert when trading is skipped due to a macro event day."""
    return (
        "🛡️ <b>[Stock ORB Skipped - Event Day]</b>\n"
        f"Event: <b>{html.escape(event_name)}</b>\n"
        "Standing aside from new Stock ORB entries today."
    )


def format_stock_orb_entry(
    mode: str,
    stock: str,
    direction: str,
    symbol: str,
    filled_qty: int,
    fill_px: float,
    target_px: float,
    sl_px: float,
    spot: float,
    orb_low: float,
    orb_high: float,
    adx14: float,
    rsi5: float,
    rsi15: float,
) -> str:
    """Format an HTML alert for a filled 4-ITM option entry."""
    return (
        f"<b>[STOCK-ORB-{html.escape(mode)}] ENTRY {html.escape(direction)} "
        f"({html.escape(stock)})</b>\n"
        f"Bought <code>{html.escape(symbol)}</code> x {filled_qty} @ ₹{fill_px:.2f}\n"
        f"Target: ₹{target_px:.2f} | SL: ₹{sl_px:.2f}\n"
        f"Spot: {spot:.1f} | ORB: [{orb_low:.1f}, {orb_high:.1f}]\n"
        f"ADX14: {adx14:.1f} | RSI5: {rsi5:.1f} | RSI15: {rsi15:.1f}"
    )


def format_stock_orb_entry_failed(mode: str, symbol: str, fill_msg: str) -> str:
    """Format an HTML alert when an option entry order fails to fill."""
    return (
        f"<b>[STOCK-ORB-{html.escape(mode)}] ENTRY FAILED</b>\n"
        f"<code>{html.escape(symbol)}</code>: {html.escape(fill_msg)}"
    )


def format_stock_orb_entry_unresolved(mode: str, symbol: str, fill_msg: str) -> str:
    """Format an HTML alert when entry fill verification cannot read the broker book."""
    return (
        f"<b>[STOCK-ORB-{html.escape(mode)}] ENTRY UNRESOLVED</b>\n"
        f"<code>{html.escape(symbol)}</code>: {html.escape(fill_msg)}\n"
        "Broker book unreadable - not trading this stock until resolved."
    )


def format_stock_orb_exit(
    mode: str,
    reason: str,
    symbol: str,
    total_filled: int,
    exit_px: float,
    entry_px: float,
    pnl: float,
) -> str:
    """Format an HTML alert when a long option position exits completely."""
    return (
        f"<b>[STOCK-ORB-{html.escape(mode)}] EXIT ({html.escape(reason)})</b>\n"
        f"Sold <code>{html.escape(symbol)}</code> x {total_filled} @ ₹{exit_px:.2f} "
        f"(Entry: ₹{entry_px:.2f})\n"
        f"Realized P&amp;L: <b>₹{pnl:+,.2f}</b>"
    )


def format_stock_orb_partial_exit(
    mode: str,
    symbol: str,
    recorded_qty: int,
    rem_qty: int,
) -> str:
    """Format an HTML alert when an exit order fills only part of the position."""
    return (
        f"🚨 <b>[STOCK-ORB-{html.escape(mode)}] PARTIAL EXIT RECORDED</b>\n"
        f"<code>{html.escape(symbol)}</code> closed {recorded_qty} qty before completion "
        f"({rem_qty} remaining). Retrying remainder."
    )


def format_stock_orb_already_flat(symbol: str, reason: str, pnl: float) -> str:
    """Format an HTML alert when pre-exit reconciliation finds zero long qty at the broker."""
    return (
        "ℹ️ <b>[STOCK-ORB-LIVE] ALREADY FLAT AT BROKER</b>\n"
        f"<code>{html.escape(symbol)}</code> is already flat in Kite. "
        f"Skipped {html.escape(reason)} exit order; marked CLOSED "
        f"(estimated P&amp;L ₹{pnl:+,.2f})."
    )


def format_stock_orb_broker_reconciled(symbol: str, pnl: float) -> str:
    """Format an HTML alert when periodic reconciliation finds an open leg closed at the broker."""
    return (
        "<b>[STOCK-ORB-LIVE] BROKER RECONCILED</b>\n"
        f"<code>{html.escape(symbol)}</code> has 0 qty in Kite. "
        f"Marked CLOSED (estimated P&amp;L ₹{pnl:+,.2f})."
    )
