"""Pure quote guards, 09:25 watchlist scan, 09:30 trigger, and exit evaluators."""
from __future__ import annotations

from datetime import date, datetime, timedelta
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
from zoneinfo import ZoneInfo

from strategy.broker_utils import strip_exchange_prefix
from strategy.nifty_180_buyer.models import (
    Long180Position,
    Nifty180BuyerConfig,
    WatchCandidate,
)
from strategy.nifty_180_buyer.specs import DEFAULT_180_SPECS
from strategy.option_chain import resolve_upcoming_expiries

QuoteFn = Callable[[Sequence[str]], Tuple[Dict[str, Any], Dict[str, Any]]]
_IST = ZoneInfo("Asia/Kolkata")


def _parse_expiry_date(raw: Any) -> Optional[date]:
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if len(text) >= 10:
            try:
                return date.fromisoformat(text[:10])
            except ValueError:
                return None
    return None


def _safe_float(raw: Any, default: float = 0.0) -> float:
    if raw in (None, "") or isinstance(raw, bool):
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return default
    return val if math.isfinite(val) else default


def _safe_int(raw: Any, default: int = 0) -> int:
    if raw in (None, "") or isinstance(raw, bool):
        return default
    if isinstance(raw, float):
        if not math.isfinite(raw):
            return default
        return int(raw)
    try:
        return int(raw)
    except (TypeError, ValueError, OverflowError):
        return default


def _extract_depth_top_price(depth: Dict[str, Any], side_key: str) -> float:
    levels = depth.get(side_key)
    if isinstance(levels, list) and levels and isinstance(levels[0], dict):
        px = _safe_float(levels[0].get("price"), 0.0)
        return px if px > 0.0 else 0.0
    return 0.0


def _lookup_symbol_payload(mapping: Dict[str, Any], symbol: str) -> Optional[Dict[str, Any]]:
    bare = strip_exchange_prefix(symbol)
    for key in (symbol, f"NFO:{bare}", bare):
        val = mapping.get(key)
        if isinstance(val, dict):
            return val
    return None


def _is_spoof_ask(ask: float, ltp: float) -> bool:
    return ask > 0.0 and ltp > 0.0 and ask > 2.0 * ltp


def _spread_exceeds_limit(bid: float, ask: float, ltp: float, max_spread_pct: float) -> bool:
    if max_spread_pct <= 0.0:
        return False
    if bid <= 0.0 or ask <= 0.0 or _is_spoof_ask(ask, ltp) or ask < bid:
        return False
    mid = 0.5 * (bid + ask)
    if mid <= 0.0:
        return True
    return ((ask - bid) / mid) > max_spread_pct


def extract_leg_quote(quote_payload: Any, ltp_payload: Any) -> Tuple[float, float, float, int]:
    """Return ``(bid, ask, ltp, oi)`` while invalidating crossed or stale depth quotes."""
    bid = 0.0
    ask = 0.0
    q_ltp = 0.0
    oi = 0
    if isinstance(quote_payload, dict):
        raw_depth = quote_payload.get("depth")
        depth: Dict[str, Any] = raw_depth if isinstance(raw_depth, dict) else {}
        bid = _extract_depth_top_price(depth, "buy")
        ask = _extract_depth_top_price(depth, "sell")
        q_ltp = max(0.0, _safe_float(quote_payload.get("last_price"), 0.0))
        oi = max(0, _safe_int(quote_payload.get("oi"), 0))

    ltp_fallback = 0.0
    if isinstance(ltp_payload, dict):
        ltp_fallback = max(0.0, _safe_float(ltp_payload.get("last_price"), 0.0))

    crossed_book = bid > 0.0 and ask > 0.0 and bid > ask
    stale_depth = ltp_fallback > 0.0 and (
        q_ltp <= 0.0 or abs(ltp_fallback - q_ltp) > 0.01 * max(ltp_fallback, q_ltp)
    )
    if crossed_book or stale_depth:
        bid = 0.0
        ask = 0.0

    eff_ltp = ltp_fallback if stale_depth else (q_ltp if q_ltp > 0.0 else ltp_fallback)
    return bid, ask, eff_ltp, oi


def select_buy_ref_price(bid: float, ask: float, ltp: float) -> float:
    """Return valid ask for entry checks, falling back to LTP when ask is missing or spoofed (>2x LTP)."""
    _ = bid
    if ask > 0.0 and not _is_spoof_ask(ask, ltp):
        return float(ask)
    return float(ltp) if ltp > 0.0 else 0.0


def select_exit_bid_price(bid: float, ltp: float) -> float:
    """Return live bid for exit checks, falling back to LTP when bid is unavailable."""
    if bid > 0.0:
        return float(bid)
    return float(ltp) if ltp > 0.0 else 0.0


def _pick_side_candidate(
    side: str,
    contracts: Sequence[Dict[str, Any]],
    quotes_map: Dict[str, Any],
    ltp_map: Dict[str, Any],
    spot_ltp: float,
    target_expiry_str: str,
    cfg: Nifty180BuyerConfig,
    now_iso: str,
) -> Optional[WatchCandidate]:
    """Select the eligible contract for ``side`` with highest ``0 < buy_ref <= entry_threshold``."""
    eligible: List[Tuple[Tuple[float, float, str], WatchCandidate]] = []
    for inst in contracts:
        tsym = strip_exchange_prefix(str(inst.get("tradingsymbol") or ""))
        if not tsym:
            continue
        full_sym = f"NFO:{tsym}"
        q_payload = _lookup_symbol_payload(quotes_map, full_sym)
        l_payload = _lookup_symbol_payload(ltp_map, full_sym)
        bid, ask, ltp, oi = extract_leg_quote(q_payload, l_payload)
        if cfg.min_oi > 0 and oi < cfg.min_oi:
            continue
        if _spread_exceeds_limit(bid, ask, ltp, cfg.max_spread_pct):
            continue
        buy_ref = select_buy_ref_price(bid, ask, ltp)
        if not (0.0 < buy_ref <= cfg.entry_threshold):
            continue

        strike = _safe_float(inst.get("strike"), 0.0)
        raw_lot = _safe_int(inst.get("lot_size"), 0)
        lot_size = raw_lot if raw_lot > 0 else DEFAULT_180_SPECS.default_lot_size
        raw_tick = _safe_float(inst.get("tick_size"), 0.0)
        tick_size = raw_tick if raw_tick > 0.0 else 0.05

        candidate = WatchCandidate(
            side=side,
            symbol=full_sym,
            strike=strike,
            expiry=target_expiry_str,
            lot_size=lot_size,
            tick_size=tick_size,
            watch_price=float(buy_ref),
            captured_at=now_iso,
        )
        sort_key = (-buy_ref, abs(strike - spot_ltp), tsym)
        eligible.append((sort_key, candidate))

    if not eligible:
        return None
    eligible.sort(key=lambda item: item[0])
    return eligible[0][1]


def select_0925_watch_candidates(
    instruments: Sequence[Dict[str, Any]],
    quote_fn: QuoteFn,
    spot_ltp: float,
    today: date,
    cfg: Nifty180BuyerConfig,
    now_iso: str,
    excluded_symbols: Optional[Set[str]] = None,
) -> Tuple[Optional[WatchCandidate], Optional[WatchCandidate], str]:
    """Scan current-expiry CE/PE contracts around spot and lock nearest <= entry_threshold."""
    upcoming = resolve_upcoming_expiries(
        list(instruments),
        today_date=today,
        underlying=DEFAULT_180_SPECS.underlying,
    )
    if not upcoming:
        return None, None, "NO_UPCOMING_EXPIRY"

    target_expiry = upcoming[0]
    if cfg.skip_dte0 and target_expiry == today:
        return None, None, "SKIP_DTE0"
    if spot_ltp <= 0.0:
        return None, None, "INVALID_SPOT"

    norm_excluded = {strip_exchange_prefix(sym) for sym in (excluded_symbols or set()) if sym}
    max_dist = cfg.scan_strikes_each_side * DEFAULT_180_SPECS.strike_step
    pools: Dict[str, List[Dict[str, Any]]] = {"CE": [], "PE": []}

    for inst in instruments:
        if inst.get("name") != DEFAULT_180_SPECS.underlying:
            continue
        opt_type = str(inst.get("instrument_type") or "").strip().upper()
        if opt_type not in pools:
            continue
        if _parse_expiry_date(inst.get("expiry")) != target_expiry:
            continue
        tsym = strip_exchange_prefix(str(inst.get("tradingsymbol") or ""))
        if not tsym or tsym in norm_excluded:
            continue
        strike = _safe_float(inst.get("strike"), 0.0)
        if strike <= 0.0 or abs(strike - spot_ltp) > max_dist:
            continue
        pools[opt_type].append(inst)

    if not pools["CE"] and not pools["PE"]:
        return None, None, "NO_ELIGIBLE_CONTRACTS"

    seen_syms: Set[str] = set()
    symbols_to_query: List[str] = []
    for side in ("CE", "PE"):
        for inst in pools[side]:
            full_sym = f"NFO:{strip_exchange_prefix(str(inst.get('tradingsymbol') or ''))}"
            if full_sym not in seen_syms:
                seen_syms.add(full_sym)
                symbols_to_query.append(full_sym)

    raw_quotes, raw_ltps = quote_fn(symbols_to_query)
    quotes_map: Dict[str, Any] = raw_quotes if isinstance(raw_quotes, dict) else {}
    ltp_map: Dict[str, Any] = raw_ltps if isinstance(raw_ltps, dict) else {}
    expiry_str = target_expiry.isoformat()

    watch_ce = _pick_side_candidate("CE", pools["CE"], quotes_map, ltp_map, spot_ltp, expiry_str, cfg, now_iso)
    watch_pe = _pick_side_candidate("PE", pools["PE"], quotes_map, ltp_map, spot_ltp, expiry_str, cfg, now_iso)

    if watch_ce is None and watch_pe is None:
        return None, None, "NO_CANDIDATES"
    return watch_ce, watch_pe, "OK"


def _passes_open_direction(side: str, spot_ltp: float, spot_open: float) -> bool:
    """Return True when spot price moves in ``side`` direction relative to 09:15 open."""
    if side == "CE":
        return spot_ltp > spot_open
    return spot_ltp < spot_open


def compute_effective_exit_time(
    entry_time_iso: str,
    today: date,
    cfg: Nifty180BuyerConfig,
) -> datetime:
    """Compute naive IST mandatory exit timestamp using rolling ``hold_minutes`` capped at ``cfg.exit_time``."""
    hard_exit = datetime.combine(today, cfg.exit_time)
    if cfg.hold_minutes <= 0 or not entry_time_iso:
        return hard_exit
    try:
        parsed = datetime.fromisoformat(entry_time_iso.strip())
    except ValueError:
        return hard_exit
    entry_naive = parsed.astimezone(_IST).replace(tzinfo=None) if parsed.tzinfo is not None else parsed
    if entry_naive.date() != today:
        return hard_exit
    return min(hard_exit, entry_naive + timedelta(minutes=cfg.hold_minutes))


def evaluate_breakeven_sl(
    pos: Long180Position,
    cur_bid: float,
    cfg: Nifty180BuyerConfig,
) -> Optional[float]:
    """Return upgraded breakeven SL price once gain >= ``be_trigger_points``, else None."""
    if cfg.be_trigger_points <= 0.0 or cur_bid <= 0.0 or pos.entry_price <= 0.0:
        return None
    if (cur_bid - pos.entry_price) < cfg.be_trigger_points:
        return None
    target_sl = round(pos.entry_price + cfg.be_offset_points, 2)
    if target_sl <= pos.sl_price:
        return None
    return target_sl


def _extract_spot_from_maps(
    quotes_map: Dict[str, Any],
    ltp_map: Dict[str, Any],
    spot_symbol: str,
) -> Tuple[float, float]:
    """Extract spot ``(last_price, session_open)`` from Kite quote/ltp maps."""
    q_payload = _lookup_symbol_payload(quotes_map, spot_symbol)
    l_payload = _lookup_symbol_payload(ltp_map, spot_symbol)
    spot_ltp = 0.0
    spot_open = 0.0
    if isinstance(q_payload, dict):
        spot_ltp = max(spot_ltp, _safe_float(q_payload.get("last_price"), 0.0))
        ohlc = q_payload.get("ohlc")
        if isinstance(ohlc, dict):
            spot_open = max(spot_open, _safe_float(ohlc.get("open"), 0.0))
    if spot_ltp <= 0.0 and isinstance(l_payload, dict):
        spot_ltp = max(spot_ltp, _safe_float(l_payload.get("last_price"), 0.0))
    return spot_ltp, spot_open


def evaluate_0930_trigger(
    watch_ce: Optional[WatchCandidate],
    watch_pe: Optional[WatchCandidate],
    quote_fn: QuoteFn,
    cfg: Nifty180BuyerConfig,
    spot_ltp: float = 0.0,
    spot_open: float = 0.0,
) -> Tuple[Optional[WatchCandidate], float, str]:
    """Evaluate 09:30-09:35 breakout (> entry_threshold and <= max_entry_price), picking stronger leg."""
    candidates = [cand for cand in (watch_ce, watch_pe) if cand is not None]
    if not candidates:
        return None, 0.0, "NONE_ELIGIBLE (no watch candidates)"

    symbols = [cand.symbol for cand in candidates]
    raw_quotes, raw_ltps = quote_fn(symbols)
    quotes_map: Dict[str, Any] = raw_quotes if isinstance(raw_quotes, dict) else {}
    ltp_map: Dict[str, Any] = raw_ltps if isinstance(raw_ltps, dict) else {}

    eff_spot_ltp = spot_ltp
    eff_spot_open = spot_open
    if cfg.require_open_dir and (eff_spot_ltp <= 0.0 or eff_spot_open <= 0.0):
        map_ltp, map_open = _extract_spot_from_maps(quotes_map, ltp_map, DEFAULT_180_SPECS.spot_symbol)
        if eff_spot_ltp <= 0.0:
            eff_spot_ltp = map_ltp
        if eff_spot_open <= 0.0:
            eff_spot_open = map_open
    if cfg.require_open_dir and (eff_spot_ltp <= 0.0 or eff_spot_open <= 0.0):
        return None, 0.0, "NONE_ELIGIBLE (spot open/ltp unavailable)"

    qualified: List[Tuple[WatchCandidate, float]] = []
    rejections: List[str] = []

    for cand in candidates:
        if cfg.require_open_dir and not _passes_open_direction(cand.side, eff_spot_ltp, eff_spot_open):
            cmp_op = "<=" if cand.side == "CE" else ">="
            rejections.append(f"{cand.side} spot {eff_spot_ltp:.2f} {cmp_op} open {eff_spot_open:.2f}")
            continue
        q_payload = _lookup_symbol_payload(quotes_map, cand.symbol)
        l_payload = _lookup_symbol_payload(ltp_map, cand.symbol)
        bid, ask, ltp, _ = extract_leg_quote(q_payload, l_payload)
        ref_px = select_buy_ref_price(bid, ask, ltp)
        if cfg.entry_threshold < ref_px <= cfg.max_entry_price:
            qualified.append((cand, ref_px))
        elif ref_px <= 0.0:
            rejections.append(f"{cand.side} no quote")
        elif ref_px > cfg.max_entry_price:
            rejections.append(f"{cand.side} gap > {cfg.max_entry_price:.1f} ({ref_px:.2f})")
        else:
            rejections.append(f"{cand.side} <= {cfg.entry_threshold:.1f} ({ref_px:.2f})")

    if qualified:
        winner, win_px = max(
            qualified,
            key=lambda item: (item[1], 1 if item[0].side == "CE" else 0),
        )
        return winner, float(win_px), "TRIGGER"

    return None, 0.0, f"NONE_ELIGIBLE ({'; '.join(rejections)})"


def evaluate_open_exit_reason(
    pos: Long180Position,
    exit_bid: float,
    now_ist: datetime,
    cfg: Nifty180BuyerConfig,
) -> str:
    """Evaluate open position exit priority: TIME_EXIT -> SL_HIT -> TP_HIT."""
    now_naive = now_ist.astimezone(_IST).replace(tzinfo=None) if now_ist.tzinfo is not None else now_ist
    eff_exit = compute_effective_exit_time(pos.entry_time, now_naive.date(), cfg)
    if now_naive >= eff_exit:
        return "TIME_EXIT"
    if exit_bid > 0.0 and pos.sl_price > 0.0 and exit_bid <= pos.sl_price:
        return "SL_HIT"
    if exit_bid > 0.0 and pos.tp_price > 0.0 and exit_bid >= pos.tp_price:
        return "TP_HIT"
    return ""
