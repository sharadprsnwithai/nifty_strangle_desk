"""Pure HTML Telegram digest formatter for Stage A intraday forecasts."""
from __future__ import annotations

import html
from typing import List

from ml.kronos_intraday.contracts import ForecastSnapshot


def format_forecast_telegram_html(snapshot: ForecastSnapshot) -> str:
    """Formats a ForecastSnapshot into an escaped HTML message for TelegramNotifier."""
    header = (
        f"<b>Kronos Intraday Forecast [{html.escape(snapshot.session)}]</b>\n"
        f"Model: <code>{html.escape(snapshot.active_model)}</code> | "
        f"Health: <b>{html.escape(snapshot.model_health)}</b> | "
        f"N={snapshot.sample_count}, H={snapshot.pred_len}"
    )
    lines: List[str] = [header]
    for rec in snapshot.forecasts:
        flag = "TRADE" if rec.trade_eligible else "WATCH"
        probs = rec.probabilities
        prob_str = f"{probs.p_bull:.0%}/{probs.p_range:.0%}/{probs.p_bear:.0%}"
        anchor = f"{html.escape(rec.ref_anchor_type)}={rec.ref_anchor:.2f}"
        lines.append(
            f"• <b>{html.escape(rec.symbol)}</b> [{html.escape(rec.regime)}/{flag}] "
            f"S0={rec.S0:.2f} ({anchor}) | "
            f"P(B/R/S)={prob_str} | "
            f"Band=[{rec.L10_cal:.1f}, {rec.U90_cal:.1f}] ({rec.range_to_atr:.2f}x ATR)"
        )
    return "\n".join(lines)
