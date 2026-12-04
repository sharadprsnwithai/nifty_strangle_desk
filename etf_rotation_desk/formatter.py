"""Pure presentation formatters for the Sector ETF Rotation Desk."""

from __future__ import annotations

import html

from etf_rotation_desk.models import EtfMomentumScore, RotationConfig


def format_rotation_report(
    scores: list[EtfMomentumScore],
    picks: list[str],
    rebalance_due: bool,
    config: RotationConfig,
) -> str:
    """Format a human-readable Sector ETF Momentum Rotation report."""
    lines = [
        f"Sector ETF Momentum Rotation ({config.lookback_weeks}W Lookback | {config.rebalance_weeks}W Rebalance)",
        f"Rebalance Due: {'YES' if rebalance_due else 'NO'}",
        f"Target Allocation (Top {config.top_n}): {', '.join(picks) if picks else 'None'}",
        "",
        f"{'Rank':<4} | {'Symbol':<12} | {f'{config.lookback_weeks}W Ret':>8} | {'Price':>8}",
        "-" * 42,
    ]
    for idx, s in enumerate(scores, start=1):
        lines.append(f"{idx:<4} | {s.symbol:<12} | {s.return_pct:>+7.2f}% | {s.current_price:>8.2f}")
    return "\n".join(lines)


def format_telegram_alert(
    scores: list[EtfMomentumScore],
    to_buy: list[str],
    to_exit: list[str],
    to_hold: list[str],
    rebalance_due: bool,
    config: RotationConfig,
) -> str:
    """Format an HTML Telegram alert showing which ETFs to buy, exit, and hold."""
    buy_str = html.escape(", ".join(to_buy)) if to_buy else "None"
    exit_str = html.escape(", ".join(to_exit)) if to_exit else "None"
    hold_str = html.escape(", ".join(to_hold)) if to_hold else "None"
    status = "REBALANCE DUE" if rebalance_due else "HOLD (No Rebalance Due)"
    lines = [
        f"<b>Sector ETF Rotation ({config.lookback_weeks}W / {config.rebalance_weeks}W)</b>",
        f"Status: <b>{status}</b>",
        f"<b>BUY:</b> {buy_str}",
        f"<b>EXIT:</b> {exit_str}",
        f"<b>HOLD:</b> {hold_str}",
        "",
        "<b>Top Rankings:</b>",
    ]
    for idx, s in enumerate(scores[:4], start=1):
        lines.append(f"{idx}. {html.escape(s.symbol)}: {s.return_pct:+.2f}% (₹{s.current_price:.2f})")
    return "\n".join(lines)
