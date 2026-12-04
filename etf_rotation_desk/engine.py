"""Core ranking and rebalance logic for the Sector ETF Rotation Desk."""

from __future__ import annotations

from datetime import date

from etf_rotation_desk.models import EtfMomentumScore, RotationConfig, RotationState
from etf_rotation_desk.ports import StateStore, WeeklyPriceFeed


def rank_sector_etfs(config: RotationConfig, feed: WeeklyPriceFeed) -> list[EtfMomentumScore]:
    """Fetch weekly closes and rank universe ETFs by trailing lookback return."""
    scores: list[EtfMomentumScore] = []
    min_bars = config.lookback_weeks + 1
    for symbol in config.universe:
        closes = feed.get_weekly_closes(symbol)
        if len(closes) < min_bars:
            continue
        current = closes[-1]
        past = closes[-min_bars]
        if past <= 0:
            continue
        ret_pct = ((current - past) / past) * 100.0
        scores.append(
            EtfMomentumScore(
                symbol=symbol,
                current_price=round(current, 2),
                lookback_price=round(past, 2),
                return_pct=round(ret_pct, 2),
            )
        )
    scores.sort(key=lambda s: s.return_pct, reverse=True)
    return scores


def select_top_picks(scores: list[EtfMomentumScore], config: RotationConfig) -> list[str]:
    """Select top_n ETFs with positive momentum, falling back to hedge_symbol."""
    return [
        s.symbol if s.return_pct > 0.0 else config.hedge_symbol
        for s in scores[: config.top_n]
    ]


def compute_rebalance_actions(
    previous_picks: list[str], new_picks: list[str]
) -> tuple[list[str], list[str], list[str]]:
    """Return (to_buy, to_exit, to_hold) comparing previous and new picks."""
    prev_set = set(previous_picks)
    new_set = set(new_picks)
    to_buy = [p for p in new_picks if p not in prev_set]
    to_exit = [p for p in previous_picks if p not in new_set]
    to_hold = [p for p in new_picks if p in prev_set]
    return to_buy, to_exit, to_hold


def build_alert_actions(
    previous_picks: list[str], new_picks: list[str], rebalance_due: bool
) -> tuple[list[str], list[str], list[str]]:
    """Return (to_buy, to_exit, to_hold) respecting whether rebalance is due."""
    if not rebalance_due:
        return [], [], list(previous_picks)
    return compute_rebalance_actions(previous_picks, new_picks)


def is_rebalance_due(state: RotationState, config: RotationConfig, as_of: date) -> bool:
    """Return True if no prior rebalance exists or rebalance_weeks have elapsed."""
    if not state.last_rebalance_date:
        return True
    try:
        last_dt = date.fromisoformat(state.last_rebalance_date)
    except ValueError:
        return True
    return (as_of - last_dt).days >= config.rebalance_weeks * 7


def run_rotation_check(
    config: RotationConfig,
    feed: WeeklyPriceFeed,
    store: StateStore,
    as_of: date | None = None,
    apply_rebalance: bool = False,
) -> tuple[list[EtfMomentumScore], list[str], bool]:
    """Evaluate ETF rankings, determine target picks, and optionally persist rebalance."""
    today = as_of or date.today()
    state = store.load()
    scores = rank_sector_etfs(config, feed)
    picks = select_top_picks(scores, config)
    due = is_rebalance_due(state, config, today)

    if apply_rebalance and due:
        state.last_rebalance_date = today.isoformat()
        state.active_picks = picks
        store.save(state)

    return scores, picks, due
