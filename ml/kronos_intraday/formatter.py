"""Pure HTML Telegram digest formatter for Stage A intraday forecasts."""
from __future__ import annotations

import html
from typing import List

from ml.kronos_intraday.contracts import ForecastRecord, ForecastSnapshot


def _format_header(snapshot: ForecastSnapshot) -> str:
    return (
        f"<b>Kronos Intraday Forecast [{html.escape(snapshot.session)}]</b>\n"
        f"Model: <code>{html.escape(snapshot.active_model)}</code> | "
        f"Health: <b>{html.escape(snapshot.model_health)}</b> | "
        f"N={snapshot.sample_count}, H={snapshot.pred_len}"
    )


_PLAN_TAGS = {
    "BULLISH": "SELL_PE",
    "BEARISH": "SELL_CE",
    "NEUTRAL": "STRANGLE",
}


def _format_record_line(rec: ForecastRecord) -> str:
    if rec.trade_eligible:
        flag = _PLAN_TAGS.get(rec.regime, "TRADE")
    elif not rec.execution_enabled:
        flag = "WATCH"
    else:
        flag = "NO_TRADE"
    probs = rec.probabilities
    prob_str = f"{probs.p_bull:.0%}/{probs.p_range:.0%}/{probs.p_bear:.0%}"
    anchor = f"{html.escape(rec.ref_anchor_type)}={rec.ref_anchor:.2f}"
    return (
        f"• <b>{html.escape(rec.symbol)}</b> [{html.escape(rec.regime)}/{flag}] "
        f"S0={rec.S0:.2f} ({anchor}) | "
        f"P(B/R/S)={prob_str} | "
        f"Band=[{rec.L10_cal:.1f}, {rec.U90_cal:.1f}] ({rec.range_to_atr:.2f}x ATR)"
    )


def format_forecast_telegram_html(snapshot: ForecastSnapshot) -> str:
    """Formats a ForecastSnapshot into an escaped HTML message for TelegramNotifier."""
    lines: List[str] = [_format_header(snapshot)]
    lines.extend(_format_record_line(rec) for rec in snapshot.forecasts)
    return "\n".join(lines)


def format_forecast_telegram_chunks(
    snapshot: ForecastSnapshot,
    max_chars: int = 4096,
) -> List[str]:
    """Formats a ForecastSnapshot into Telegram-safe HTML chunks <= max_chars."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")

    header = _format_header(snapshot)
    cont_header = (
        f"<b>Kronos Intraday Forecast [{html.escape(snapshot.session)}] (cont.)</b>"
    )
    record_lines = [_format_record_line(rec) for rec in snapshot.forecasts]
    if not record_lines:
        return [header[:max_chars]]

    chunks: List[str] = []
    current = header if len(header) <= max_chars else header[:max_chars]

    for line in record_lines:
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) <= max_chars:
            current = candidate
            continue

        if current:
            chunks.append(current)

        with_cont = f"{cont_header}\n{line}"
        if len(with_cont) <= max_chars:
            current = with_cont
        elif len(line) <= max_chars:
            current = line
        else:
            # Only split mid-line if a single formatted line exceeds max_chars.
            for start in range(0, len(line), max_chars):
                piece = line[start : start + max_chars]
                if start + max_chars < len(line):
                    chunks.append(piece)
                else:
                    current = piece

    if current:
        chunks.append(current)
    return chunks
