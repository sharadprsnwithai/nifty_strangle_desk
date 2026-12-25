"""Pure Telegram HTML message formatters for trading desks and runtime alerts."""
from __future__ import annotations

import html
from datetime import date
from pathlib import Path
from typing import Any


def format_state_fallback_warning(primary: Path | str, err: Exception, fallback: Path | str) -> str:
    return (
        f"⚠️ <b>State Warning</b>: Primary state save failed at <code>{html.escape(str(primary))}</code> "
        f"({html.escape(str(err))}). State saved to fallback <code>{html.escape(str(fallback))}</code>."
    )


def format_daily_desk_plan(today_d: date | str, adr14: float, max_adr14: float) -> str:
    if adr14 > max_adr14:
        return (
            f"📊 <b>Daily Desk Plan ({today_d})</b>\n"
            f"NIFTY 14D ADR: <b>{adr14:.1f} pts</b> (&gt; {max_adr14:.0f} pts)\n"
            f"• <b>Desk 1 (Strangle):</b> PAUSED today\n"
            f"• <b>Desk 4 (Directional ORB):</b> ACTIVE"
        )
    return (
        f"📊 <b>Daily Desk Plan ({today_d})</b>\n"
        f"NIFTY 14D ADR: <b>{adr14:.1f} pts</b> (&lt;= {max_adr14:.0f} pts)\n"
        f"• <b>Desk 1 (Strangle):</b> ACTIVE\n"
        f"• <b>Desk 4 (Directional ORB):</b> ACTIVE"
    )


def format_strangle_error(err_msg: str) -> str:
    return f"🚨 <b>Strangle Desk Error</b>: {html.escape(err_msg)}"


def format_strangle_skipped_event(event_name: str) -> str:
    return (
        f"🛡️ <b>[Strangle Skipped - Event Day]</b>\n"
        f"Event: <b>{html.escape(event_name)}</b>\n"
        f"Standing aside from new NIFTY strangle entries today."
    )


def format_strangle_skipped_adr(adr14: float, max_adr14: float) -> str:
    return (
        f"⚠️ <b>14-Day ADR Regime Filter</b>: NIFTY 14-day ADR is "
        f"<b>{adr14:.1f} pts</b> &gt; max {max_adr14:.0f} pts. "
        f"Skipping Desk 1 Strangle today (high-range regime)."
    )


def format_strangle_skipped_regime(regime: str, reason_msg: str) -> str:
    emoji = "🚀" if regime == "DIRECTIONAL" else "🛡️"
    return f"{emoji} <b>[Strangle Skipped - {regime} Regime]</b>\n{html.escape(reason_msg)}"


def format_strangle_skipped_trend(range_pts: Any, range_pct: Any, morning_filter_pct: float) -> str:
    return (
        f"⚠️ <b>Morning Trend Filter Triggered</b>: NIFTY 09:15–10:00 range was "
        f"<b>{range_pts} pts ({range_pct}%)</b> "
        f">= threshold {morning_filter_pct}%. Strangle entry skipped today to avoid trending momentum."
    )


def format_strangle_entry(
    mode: str,
    underlying: str,
    expiry: Any,
    total_qty: int,
    total_lots: Any,
    order_type: str,
    limit_buffer_pct: float,
    ce_symbol: str,
    ce_price: float,
    ce_tgt: float,
    pe_symbol: str,
    pe_price: float,
    pe_tgt: float,
    exit_rule_desc: str,
) -> str:
    return (
        f"🚀 <b>{underlying} 10:00 AM Strangle Opened [{mode}]</b>\n"
        f"Expiry: <code>{expiry}</code> | Qty: {total_qty} ({total_lots} lots)\n"
        f"Order Type: <code>{order_type}</code> (Buffer: {limit_buffer_pct*100:.0f}%)\n"
        f"• <b>CALL</b>: <code>{ce_symbol}</code> @ Rs {ce_price:.2f} | Target: Rs {ce_tgt:.2f}\n"
        f"• <b>PUT</b>: <code>{pe_symbol}</code> @ Rs {pe_price:.2f} | Target: Rs {pe_tgt:.2f}\n"
        f"• <b>Exit Rules</b>: {exit_rule_desc}"
    )


def format_strangle_entry_abort(
    mode: str,
    order_timeout: int,
    ce_symbol: str,
    ce_status: Any,
    ce_filled: int,
    pe_symbol: str,
    pe_status: Any,
    pe_filled: int,
    total_qty: int,
) -> str:
    return (
        f"⚠️ <b>Entry Order Abort / Timeout [{mode}]</b>\n"
        f"Entry orders failed to complete within {order_timeout}s.\n"
        f"• <b>CALL ({ce_symbol})</b>: Status=<code>{ce_status}</code>, Filled={ce_filled}/{total_qty}\n"
        f"• <b>PUT ({pe_symbol})</b>: Status=<code>{pe_status}</code>, Filled={pe_filled}/{total_qty}\n"
        f"All pending orders cancelled. Any filled shares squared off immediately."
    )


def format_strangle_re_adopted(leg_name: str, symbol: str, broker_qty: int, sl_price: float) -> str:
    return (
        f"🚨 <b>Residual Short Re-Adopted</b>: {leg_name.upper()} <code>{symbol}</code> "
        f"qty {broker_qty} was still open at the broker after the session ended. "
        f"It is now managed (SL ₹{sl_price:.2f})."
    )


def format_strangle_already_flat(leg_name: str, symbol: str, reason: str) -> str:
    return (
        f"ℹ️ <b>[STRANGLE-LIVE] ALREADY FLAT AT BROKER</b>: {leg_name.upper()} <code>{symbol}</code> "
        f"is already flat in Kite. Skipped {reason} exit order."
    )


def format_strangle_exit_rejected(leg_name: str, symbol: str, reason: str, order_status: str, err_msg: str) -> str:
    return (
        f"🚨 <b>Exit Order {order_status}</b>: Failed to exit {leg_name.upper()} "
        f"<code>{symbol}</code> ({reason}): {err_msg}"
    )


def format_strangle_exit_failed(leg_name: str, symbol: str, reason: str, err: Exception) -> str:
    return f"🚨 <b>Order Exit Failed</b>: Failed to exit {leg_name.upper()} <code>{symbol}</code> ({reason}): {err}"


def format_strangle_incomplete_escalated_exit(leg_name: str, symbol: str, filled_qty: int, total_qty: int) -> str:
    return (
        f"🚨 <b>Incomplete Escalated Exit</b>: {leg_name.upper()} <code>{symbol}</code> "
        f"filled {filled_qty}/{total_qty}. Retrying next tick!"
    )


def format_strangle_partial_exit(leg_name: str, symbol: str, filled_qty: int, total_qty: int, recorded: bool = False) -> str:
    if recorded:
        return (
            f"🚨 <b>Partial Exit Recorded</b>: {leg_name.upper()} <code>{symbol}</code> "
            f"filled {filled_qty}/{total_qty} before the order failed. Remainder retries next tick."
        )
    return (
        f"⚠️ <b>Partial Exit Fill</b>: {leg_name.upper()} <code>{symbol}</code> "
        f"filled {filled_qty}/{total_qty}. Remaining {total_qty - filled_qty} will retry next tick."
    )


def format_strangle_exit_timeout(leg_name: str, symbol: str) -> str:
    return (
        f"⚠️ <b>Exit Order Timeout</b>: Limit order for {leg_name.upper()} <code>{symbol}</code> "
        f"did not fill within 10s. Order cancelled. Retrying next tick."
    )


def format_strangle_roll(leg_name: str, new_sym: str, exec_px: float, target_price: float) -> str:
    return (
        f"🔄 <b>ROLLED {leg_name.upper()} LEG TO ATM</b>: Sold <code>{new_sym}</code> @ ₹{exec_px:.2f} "
        f"(Target: ₹{target_price:.2f})"
    )


def format_strangle_portfolio_single_leg(
    total_loss: float,
    max_loss: float,
    exit_leg_label: str,
    exit_px: float,
    leg_pnl: float,
    other_label: str,
    other_entry: float,
    day_pnl: float,
) -> str:
    return (
        f"🚨 <b>PORTFOLIO 10K THRESHOLD HIT</b>: Total loss ₹{abs(total_loss):,.2f} >= ₹{max_loss:,.2f}.\n"
        f"Exited losing {exit_leg_label} leg @ ₹{exit_px:.2f} (Loss: ₹{leg_pnl:+,.2f}).\n"
        f"{other_label} leg remains <b>OPEN</b> (cost trail armed at ₹{other_entry:.2f}) to harvest decay!\n\n"
        f"📊 <b>Current Day P&L: ₹{day_pnl:+,.2f}</b>"
    )


def format_strangle_portfolio_stop(total_loss: float, max_loss: float, scope_desc: str, day_pnl: float) -> str:
    return (
        f"🚨 <b>PORTFOLIO STOP LOSS HIT</b>: Total loss ₹{abs(total_loss):,.2f} >= ₹{max_loss:,.2f}. {scope_desc}\n\n"
        f"📊 <b>Total Day Realized P&L: ₹{day_pnl:+,.2f}</b>"
    )


def format_strangle_leg_sl(
    leg_label: str,
    sym: str,
    exit_px: float,
    sl_px: float,
    other_label: str,
    trail_note: str,
    leg_pnl: float,
    day_pnl: float,
) -> str:
    return (
        f"🛑 <b>STOP LOSS HIT</b>: {leg_label} <code>{sym}</code> exited @ ₹{exit_px:.2f} (SL: ₹{sl_px:.2f})\n"
        f"{other_label} leg remains <b>OPEN</b> to harvest theta decay!{trail_note}\n"
        f"Leg Realized P&L: <b>₹{leg_pnl:+,.2f}</b>\n\n"
        f"📊 <b>Current Day P&L: ₹{day_pnl:+,.2f}</b>"
    )


def format_strangle_decay_target(
    leg_label: str,
    sym: str,
    exit_px: float,
    target_px: float,
    leg_pnl: float,
    day_pnl: float,
) -> str:
    return (
        f"🎯 <b>DECAY TARGET REACHED</b>: {leg_label} <code>{sym}</code> exited @ ₹{exit_px:.2f} (Target: ₹{target_px:.2f})\n"
        f"Leg Realized P&L: <b>₹{leg_pnl:+,.2f}</b>\n\n"
        f"📊 <b>Total Day Realized P&L: ₹{day_pnl:+,.2f}</b>"
    )


def format_strangle_cutoff_exit(exit_time_str: str, ce_px: float, pe_px: float, day_pnl: float) -> str:
    return (
        f"🏁 <b>{exit_time_str} Cutoff Exit</b>: Closed open legs (CE @ ₹{ce_px:.2f}, PE @ ₹{pe_px:.2f})\n\n"
        f"📊 <b>Total Day Realized P&L: ₹{day_pnl:+,.2f}</b>"
    )


def format_strangle_completed(ce_reason: Any, ce_pnl: float, pe_reason: Any, pe_pnl: float, total_pnl: float) -> str:
    return (
        f"📊 <b>Strangle Session Completed</b>\n\n"
        f"• CE ({ce_reason}): ₹{ce_pnl:+,.2f}\n"
        f"• PE ({pe_reason}): ₹{pe_pnl:+,.2f}\n\n"
        f"📊 <b>Total Day Realized P&L: ₹{total_pnl:+,.2f}</b>"
    )


def format_orb_skipped_event(event_name: str) -> str:
    return (
        f"🛡️ <b>[ORB Skipped - Event Day]</b>\n"
        f"Event: <b>{html.escape(event_name)}</b>\n"
        f"Standing aside from new NIFTY ORB entries today."
    )


def format_orb_entry_unresolved(mode: str, symbol: str, fill_msg: str) -> str:
    return (
        f"<b>[ORB-{mode}] ENTRY UNRESOLVED</b>\n<code>{symbol}</code>: {fill_msg}\n"
        f"Broker book unreadable - not trading until resolved."
    )


def format_orb_entry_failed(mode: str, symbol: str, fill_msg: str) -> str:
    return f"<b>[ORB-{mode}] ENTRY FAILED</b>\n<code>{symbol}</code>: {fill_msg}"


def format_orb_entry(
    mode: str,
    direction: str,
    symbol: str,
    filled_qty: int,
    fill_px: float,
    distance: float,
    spot: float,
    orb_low: float,
    orb_high: float,
    adx14: float,
    rsi5: float,
    rsi15: float,
) -> str:
    return (
        f"<b>[ORB-{mode}] ENTRY {direction}</b>\n"
        f"Sold <code>{symbol}</code> x {filled_qty} @ ₹{fill_px:.2f}\n"
        f"Effective initial stop: {fill_px + distance:.2f} (+{distance:.2f} points)\n"
        f"Spot: {spot:.1f} | ORB: [{orb_low:.1f}, {orb_high:.1f}]\n"
        f"ADX14: {adx14:.1f} | RSI5: {rsi5:.1f} | RSI15: {rsi15:.1f}"
    )


def format_orb_broker_reconciled(symbol: str, pnl: float) -> str:
    return (
        f"<b>[ORB-LIVE] BROKER RECONCILED</b>\n<code>{symbol}</code> has 0 qty in Kite. "
        f"Marked CLOSED (estimated P&amp;L ₹{pnl:+,.2f})."
    )


def format_orb_already_flat(symbol: str, reason: str, pnl: float) -> str:
    return (
        f"<b>[ORB-LIVE] ALREADY FLAT AT BROKER</b>\n<code>{symbol}</code> is already flat in Kite. "
        f"Skipped {reason} exit order; marked CLOSED (estimated P&amp;L ₹{pnl:+,.2f})."
    )


def format_orb_partial_exit(mode: str, symbol: str, recorded_qty: int, rem_qty: int) -> str:
    return (
        f"🚨 <b>[ORB-{mode}] PARTIAL EXIT RECORDED</b>\n"
        f"<code>{symbol}</code> closed {recorded_qty} qty before slice failure ({rem_qty} remaining). Retrying remainder."
    )


def format_orb_exit(
    mode: str,
    reason: str,
    symbol: str,
    total_filled: int,
    exit_px: float,
    entry_px: float,
    pnl: float,
) -> str:
    return (
        f"<b>[ORB-{mode}] EXIT ({reason})</b>\n"
        f"Bought <code>{symbol}</code> x {total_filled} @ ₹{exit_px:.2f} (Entry: ₹{entry_px:.2f})\n"
        f"Realized P&amp;L: <b>₹{pnl:+,.2f}</b>"
    )


def format_nifty_regime_classified(
    regime: str,
    direction: str,
    conviction: str,
    confidence: float,
    source: str,
    range_pct: Any,
    india_vix: Any,
    rationale: str,
) -> str:
    emoji = "🚀" if regime == "DIRECTIONAL" else ("📊" if regime == "NON_DIRECTIONAL" else "🛡️")
    return (
        f"{emoji} <b>[NIFTY 09:45 AM Regime Classified]</b>\n"
        f"Regime: <b>{html.escape(regime)}</b> ({html.escape(direction)})\n"
        f"Conviction: <b>{html.escape(conviction)}</b> (Conf: {confidence:.2f}) | "
        f"Source: <code>{html.escape(source)}</code>\n"
        f"Morning Range: {float(range_pct):.2f}% | India VIX: {html.escape(str(india_vix))}\n"
        f"<i>Rationale:</i> {html.escape(rationale)}"
    )


def format_mcx_spread_entry(
    mode: str,
    symbol: str,
    direction: str,
    short_tsym: str,
    long_tsym: str,
    lots: int,
    credit: float,
    spot: float,
    ema20: float,
    dte_cal: int,
) -> str:
    return (
        f"🟡 <b>[MCX-{html.escape(mode)}] {html.escape(symbol)} {html.escape(direction)} ENTRY</b>\n"
        f"• <b>SELL:</b> <code>{html.escape(short_tsym)}</code> x {lots}\n"
        f"• <b>BUY Hedge:</b> <code>{html.escape(long_tsym)}</code> x {lots}\n"
        f"• <b>Net Credit:</b> ₹{credit:,.2f}/unit | <b>DTE:</b> {dte_cal}d\n"
        f"• <b>Fut Spot:</b> {spot:,.1f} | <b>EMA20:</b> {ema20:,.1f}"
    )


def format_mcx_spread_exit(
    mode: str,
    symbol: str,
    reason: str,
    short_tsym: str,
    long_tsym: str,
    entry_credit: float,
    exit_spread: float,
    net_pnl: float,
    costs: float,
) -> str:
    emoji = "✅" if net_pnl >= 0 else "❌"
    return (
        f"{emoji} <b>[MCX-{html.escape(mode)}] {html.escape(symbol)} EXIT ({html.escape(reason)})</b>\n"
        f"• <b>Short:</b> <code>{html.escape(short_tsym)}</code> | <b>Long:</b> <code>{html.escape(long_tsym)}</code>\n"
        f"• <b>Credit:</b> ₹{entry_credit:,.2f} → <b>Buyback:</b> ₹{exit_spread:,.2f}\n"
        f"• <b>Costs:</b> ₹{costs:,.2f} | <b>Net P&amp;L:</b> ₹{net_pnl:+,.2f}"
    )


def format_hb_stock_entry(
    mode: str,
    underlying: str,
    opt_tsym: str,
    qty: int,
    lots: int,
    entry_price: float,
    spot: float,
    ema20_h: float,
    ema200: float,
    w_rsi: float,
    beta60: float,
    dte_t: int,
    expiry: Any,
    otm_pct: float = 0.04,
) -> str:
    """Format a Telegram notification for a Short Put entry on the HB Stock Seller desk."""
    credit_rs = entry_price * qty
    otm_int = int(round(otm_pct * 100))
    return (
        f"🟢 <b>[HB-STOCK-{html.escape(mode)}] {html.escape(underlying)} SHORT {otm_int}%-OTM PE ENTRY</b>\n"
        f"• <b>SELL:</b> <code>{html.escape(opt_tsym)}</code> x {qty} ({lots} lots) @ ₹{entry_price:,.2f} "
        f"(Credit ₹{credit_rs:,.0f})\n"
        f"• <b>Spot:</b> {spot:,.1f} (&gt; 20EMA-H {ema20_h:,.1f} &amp; 200EMA {ema200:,.1f})\n"
        f"• <b>Wk-RSI:</b> {w_rsi:.1f} | <b>Beta60:</b> {beta60:.2f} | <b>DTE:</b> {dte_t}t ({html.escape(str(expiry))})"
    )


def format_hb_stock_exit(
    mode: str,
    underlying: str,
    reason: str,
    opt_tsym: str,
    qty: int,
    entry_px: float,
    exit_px: float,
    net_pnl: float,
    costs: float,
    hold_days: int,
) -> str:
    """Format a Telegram notification for a Short Put exit on the HB Stock Seller desk."""
    emoji = "✅" if net_pnl >= 0 else "❌"
    return (
        f"{emoji} <b>[HB-STOCK-{html.escape(mode)}] {html.escape(underlying)} EXIT ({html.escape(reason)})</b>\n"
        f"• <b>Contract:</b> <code>{html.escape(opt_tsym)}</code> x {qty}\n"
        f"• <b>Entry:</b> ₹{entry_px:,.2f} → <b>Exit:</b> ₹{exit_px:,.2f} | <b>Hold:</b> {hold_days}d\n"
        f"• <b>Costs:</b> ₹{costs:,.2f} | <b>Net P&amp;L:</b> ₹{net_pnl:+,.2f}"
    )


def format_hb_stock_partial(mode: str, side: str, opt_tsym: str, filled: int, target: int) -> str:
    """Format a partial fill alert for HB Stock Seller desk."""
    return (
        f"⚠️ <b>[HB-STOCK-{html.escape(mode)}] {html.escape(side)} PARTIAL</b>: "
        f"<code>{html.escape(opt_tsym)}</code> filled {filled}/{target}"
    )


def format_hb_stock_unresolved(mode: str, side: str, opt_tsym: str, detail: str) -> str:
    """Format an unresolved order alert for HB Stock Seller desk."""
    return (
        f"⚠️ <b>[HB-STOCK-{html.escape(mode)}] UNRESOLVED {html.escape(side)}</b>: "
        f"<code>{html.escape(opt_tsym)}</code>\n{html.escape(detail)}"
    )


def format_hb_stock_already_flat(underlying: str, opt_tsym: str, reason: str, est_pnl: float) -> str:
    """Format an already-flat broker notice before exit."""
    return (
        f"ℹ️ <b>[HB-STOCK] {html.escape(underlying)} ALREADY FLAT ({html.escape(reason)})</b>\n"
        f"<code>{html.escape(opt_tsym)}</code> had 0 short qty at broker. Est P&amp;L: ₹{est_pnl:+,.2f}"
    )


def format_hb_stock_reconciled(underlying: str, opt_tsym: str, detail: str) -> str:
    """Format a broker position reconciliation alert."""
    return (
        f"🔄 <b>[HB-STOCK] {html.escape(underlying)} RECONCILED</b>: "
        f"<code>{html.escape(opt_tsym)}</code> — {html.escape(detail)}"
    )


def format_hb_stock_universe_refresh(count: int, top_summary: str) -> str:
    """Format a weekly High-Beta universe refresh summary."""
    return (
        f"📋 <b>[HB-STOCK] Universe Refreshed ({count} F&amp;O stocks)</b>\n"
        f"{html.escape(top_summary)}"
    )


def format_hb_stock_regime_skip(
    mode: str,
    reasons: Any,
    spot: float,
    ema50: float,
    vix: float,
    vix_ma5: float,
) -> str:
    """Format a regime gate skip alert for Bull Short Puts."""
    reason_str = "; ".join(str(r) for r in reasons) if isinstance(reasons, (list, tuple)) else str(reasons)
    return (
        f"🛡️ <b>[HB-STOCK-{html.escape(mode)}] ENTRY SCAN SKIPPED (REGIME GATE)</b>: {html.escape(reason_str)}\n"
        f"• <b>NIFTY:</b> {spot:,.1f} (50EMA {ema50:,.1f}) | <b>VIX:</b> {vix:.2f} (5D MA {vix_ma5:.2f})"
    )


def format_hb_stock_earnings_skip(mode: str, skipped: Any) -> str:
    """Format an earnings guard skip summary."""
    if isinstance(skipped, (list, tuple)):
        items = ", ".join(f"{html.escape(str(sym))} ({html.escape(str(dt))})" for sym, dt in skipped)
    else:
        items = html.escape(str(skipped))
    return f"📆 <b>[HB-STOCK-{html.escape(mode)}] RESULTS GUARD (EARNINGS AVOIDED)</b>: {items}"


def format_hb_stock_error(err_msg: str) -> str:
    """Format an unhandled loop error alert for HB Stock Seller desk."""
    return f"🚨 <b>[HB-STOCK] Desk Error</b>: {html.escape(err_msg)}"


def format_hb_bear_spread_entry(
    mode: str,
    underlying: str,
    short_tsym: str,
    long_tsym: str,
    qty: int,
    lots: int,
    entry_credit: float,
    short_px: float,
    long_px: float,
    spot: float,
    ema20: float,
    ema50: float,
    vix: float,
    dte_t: int,
    expiry: Any,
) -> str:
    """Format a Telegram notification for a Bear Call Credit Spread entry."""
    credit_rs = entry_credit * qty
    return (
        f"🔴 <b>[HB-STOCK-BEAR-{html.escape(mode)}] {html.escape(underlying)} CALL SPREAD ENTRY</b>\n"
        f"• <b>SELL Short:</b> <code>{html.escape(short_tsym)}</code> x {qty} ({lots} lots) @ ₹{short_px:,.2f}\n"
        f"• <b>BUY Wing:</b> <code>{html.escape(long_tsym)}</code> x {qty} @ ₹{long_px:,.2f}\n"
        f"• <b>Net Credit:</b> ₹{entry_credit:,.2f} (₹{credit_rs:,.0f}) | <b>DTE:</b> {dte_t}t ({html.escape(str(expiry))})\n"
        f"• <b>NIFTY:</b> {spot:,.1f} (&lt; EMA20 {ema20:,.1f} &amp; EMA50 {ema50:,.1f}) | <b>VIX:</b> {vix:.2f}"
    )


def format_hb_bear_spread_exit(
    mode: str,
    underlying: str,
    reason: str,
    short_tsym: str,
    long_tsym: str,
    qty: int,
    entry_credit: float,
    exit_debit: float,
    net_pnl: float,
    costs: float,
    hold_days: int,
) -> str:
    """Format a Telegram notification for a Bear Call Credit Spread exit."""
    emoji = "✅" if net_pnl >= 0 else "❌"
    return (
        f"{emoji} <b>[HB-STOCK-BEAR-{html.escape(mode)}] {html.escape(underlying)} EXIT ({html.escape(reason)})</b>\n"
        f"• <b>Short:</b> <code>{html.escape(short_tsym)}</code> | <b>Long:</b> <code>{html.escape(long_tsym)}</code> x {qty}\n"
        f"• <b>Credit:</b> ₹{entry_credit:,.2f} → <b>Debit:</b> ₹{exit_debit:,.2f} | <b>Hold:</b> {hold_days}d\n"
        f"• <b>Costs:</b> ₹{costs:,.2f} | <b>Net P&amp;L:</b> ₹{net_pnl:+,.2f}"
    )



def format_mcx_spread_error(err_msg: str) -> str:
    return f"🚨 <b>MCX Spread Desk Error</b>: {html.escape(err_msg)}"


def format_hb_put_entry(
    mode: str,
    underlying: str,
    opt_tsym: str,
    qty: int,
    lots: int,
    fill_px: float,
    spot: float,
    ema20_low: float,
    ema200: float,
    weekly_rsi: float,
    beta60: float,
    dte_trading: int,
    expiry: str,
    tp_pct: float = 0.60,
) -> str:
    credit_rs = fill_px * qty
    tp_target_px = fill_px * (1.0 - tp_pct)
    return (
        f"🟢 <b>[HB-PUT-{html.escape(mode)}] {html.escape(underlying)} SHORT 4%-OTM PE</b>\n"
        f"• <b>SELL:</b> <code>{html.escape(opt_tsym)}</code> x {lots} lot ({qty} qty) @ ₹{fill_px:,.2f}\n"
        f"• <b>Credit:</b> ₹{credit_rs:,.0f} | <b>TP Target ({tp_pct * 100:.0f}%):</b> ₹{tp_target_px:,.2f}\n"
        f"• <b>Expiry:</b> {html.escape(expiry)} ({dte_trading} trading DTE)\n"
        f"• <b>Spot:</b> ₹{spot:,.2f} | <b>EMA20-Low SL:</b> ₹{ema20_low:,.2f} | <b>EMA200:</b> ₹{ema200:,.2f}\n"
        f"• <b>Weekly RSI14:</b> {weekly_rsi:.1f} | <b>Beta60:</b> {beta60:.2f}"
    )


def format_hb_put_exit(
    mode: str,
    underlying: str,
    reason: str,
    opt_tsym: str,
    qty: int,
    entry_px: float,
    exit_px: float,
    net_pnl: float,
    costs: float,
    hold_days: int,
) -> str:
    emoji = "✅" if net_pnl >= 0 else "❌"
    return (
        f"{emoji} <b>[HB-PUT-{html.escape(mode)}] {html.escape(underlying)} EXIT ({html.escape(reason)})</b>\n"
        f"• <b>BUY-TO-COVER:</b> <code>{html.escape(opt_tsym)}</code> x {qty}\n"
        f"• <b>Entry:</b> ₹{entry_px:,.2f} → <b>Exit:</b> ₹{exit_px:,.2f} ({hold_days}d)\n"
        f"• <b>Costs:</b> ₹{costs:,.2f} | <b>Net P&amp;L:</b> ₹{net_pnl:+,.2f}"
    )


def format_hb_put_partial(mode: str, side: str, opt_tsym: str, filled: int, target: int) -> str:
    return (
        f"⚠️ <b>[HB-PUT-{html.escape(mode)}] PARTIAL {html.escape(side)}</b>\n"
        f"<code>{html.escape(opt_tsym)}</code> filled {filled}/{target} qty; state updated and monitored."
    )


def format_hb_put_unresolved(mode: str, side: str, opt_tsym: str, detail: str) -> str:
    return (
        f"🚨 <b>[HB-PUT-{html.escape(mode)}] {html.escape(side)} UNRESOLVED</b>\n"
        f"<code>{html.escape(opt_tsym)}</code>: {html.escape(detail)}\n"
        f"Holding order ID for broker reconciliation before retrying."
    )


def format_hb_put_already_flat(underlying: str, opt_tsym: str, reason: str, est_pnl: float) -> str:
    return (
        f"ℹ️ <b>[HB-PUT-LIVE] {html.escape(underlying)} ALREADY FLAT</b>\n"
        f"<code>{html.escape(opt_tsym)}</code> already 0 qty in Kite; skipped {html.escape(reason)} exit "
        f"(est. P&amp;L ₹{est_pnl:+,.2f})."
    )


def format_hb_put_reconciled(underlying: str, opt_tsym: str, detail: str) -> str:
    return (
        f"⚠️ <b>[HB-PUT-LIVE] {html.escape(underlying)} RECONCILED</b>\n"
        f"<code>{html.escape(opt_tsym)}</code>: {html.escape(detail)}"
    )


def format_hb_put_universe_refresh(count: int, top_summary: str) -> str:
    return (
        f"🔄 <b>[HB-PUT] Universe Refreshed ({count} High-Beta F&amp;O Stocks)</b>\n"
        f"{html.escape(top_summary)}"
    )


def format_hb_put_regime_skip(
    mode: str,
    reasons: list[str] | tuple[str, ...],
    nifty_spot: float = 0.0,
    nifty_ema50: float = 0.0,
    current_vix: float = 0.0,
    vix_ma5: float = 0.0,
) -> str:
    details = "; ".join(reasons)
    metrics: list[str] = []
    if nifty_spot > 0 or nifty_ema50 > 0:
        metrics.append(f"NIFTY {nifty_spot:,.1f} vs EMA50 {nifty_ema50:,.1f}")
    if current_vix > 0:
        metrics.append(f"VIX {current_vix:.2f} (5d MA {vix_ma5:.2f})")
    metric_line = f"\n• <b>Regime:</b> {html.escape(' | '.join(metrics))}" if metrics else ""
    return (
        f"🛡️ <b>[HB-PUT-{html.escape(mode)}] ENTRY SCAN SKIPPED (REGIME GATE)</b>\n"
        f"• <b>Blocked By:</b> {html.escape(details)}{metric_line}\n"
        f"<i>Existing short puts remain actively monitored for TP/SL/DTE exits.</i>"
    )


def format_hb_put_earnings_skip(
    mode: str,
    skipped: list[tuple[str, str]] | tuple[tuple[str, str], ...],
) -> str:
    items = ", ".join(f"{html.escape(sym)} ({html.escape(dt)})" for sym, dt in skipped[:12])
    more = f" +{len(skipped) - 12} more" if len(skipped) > 12 else ""
    return (
        f"📅 <b>[HB-PUT-{html.escape(mode)}] RESULTS GUARD — SKIPPED ENTRIES</b>\n"
        f"Avoiding new short puts near upcoming results: {items}{html.escape(more)}"
    )


def format_hb_put_error(err_msg: str) -> str:
    return f"🚨 <b>HB Put Seller Error</b>: {html.escape(err_msg)}"


def format_nifty_180_entry(
    mode: str,
    opt_type: str,
    symbol: str,
    qty: int,
    lots: int,
    entry_price: float,
    watch_price: float,
    trigger_price: float,
    sl_price: float,
    tp_price: float,
    expiry: Any,
    exit_time_str: str,
) -> str:
    """Format a Telegram HTML notification for a NIFTY 180 long option entry."""
    return (
        f"🟢 <b>[NIFTY-180-{html.escape(mode)}] BUY {html.escape(opt_type)} ENTRY</b>\n"
        f"• <b>BUY:</b> <code>{html.escape(symbol)}</code> x {qty} ({lots} lots) @ ₹{entry_price:,.2f}\n"
        f"• <b>Watch → Trigger:</b> ₹{watch_price:,.2f} → ₹{trigger_price:,.2f}\n"
        f"• <b>SL:</b> ₹{sl_price:,.2f} | <b>TP:</b> ₹{tp_price:,.2f}\n"
        f"• <b>Expiry:</b> {html.escape(str(expiry))} | <b>Time Exit:</b> {html.escape(exit_time_str)} IST"
    )


def format_nifty_180_exit(
    mode: str,
    reason: str,
    symbol: str,
    qty: int,
    entry_price: float,
    exit_price: float,
    net_pnl: float,
    costs: float,
) -> str:
    """Format a Telegram HTML notification for a NIFTY 180 long option exit."""
    emoji = "✅" if net_pnl >= 0 else "❌"
    return (
        f"{emoji} <b>[NIFTY-180-{html.escape(mode)}] EXIT ({html.escape(reason)})</b>\n"
        f"• <b>SELL:</b> <code>{html.escape(symbol)}</code> x {qty}\n"
        f"• <b>Entry:</b> ₹{entry_price:,.2f} → <b>Exit:</b> ₹{exit_price:,.2f}\n"
        f"• <b>Costs:</b> ₹{costs:,.2f} | <b>Net P&amp;L:</b> ₹{net_pnl:+,.2f}"
    )


def format_nifty_180_partial(
    mode: str,
    side: str,
    symbol: str,
    filled_qty: int,
    target_qty: int,
) -> str:
    """Format a partial fill alert for the NIFTY 180 buyer desk."""
    return (
        f"⚠️ <b>[NIFTY-180-{html.escape(mode)}] {html.escape(side)} PARTIAL</b>: "
        f"<code>{html.escape(symbol)}</code> filled {filled_qty}/{target_qty}"
    )


def format_nifty_180_unresolved(
    mode: str,
    side: str,
    symbol: str,
    detail: str,
) -> str:
    """Format an unresolved order alert for the NIFTY 180 buyer desk."""
    return (
        f"⚠️ <b>[NIFTY-180-{html.escape(mode)}] UNRESOLVED {html.escape(side)}</b>: "
        f"<code>{html.escape(symbol)}</code>\n{html.escape(detail)}"
    )


def format_nifty_180_already_flat(
    symbol: str,
    reason: str,
    est_pnl: float,
) -> str:
    """Format an already-flat broker reconciliation notice for the NIFTY 180 buyer desk."""
    return (
        f"ℹ️ <b>[NIFTY-180] ALREADY FLAT ({html.escape(reason)})</b>\n"
        f"<code>{html.escape(symbol)}</code> had 0 long qty at broker. Est P&amp;L: ₹{est_pnl:+,.2f}"
    )


def format_nifty_180_error(detail: str) -> str:
    """Format a runtime error alert for the NIFTY 180 buyer desk."""
    return f"🚨 <b>[NIFTY-180] Desk Error</b>: {html.escape(detail)}"

