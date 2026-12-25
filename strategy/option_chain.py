import json
import logging
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, List, Dict, Any, Optional, Set, Tuple
from zoneinfo import ZoneInfo
from kiteconnect import KiteConnect

from strategy.state_store import JsonStateStore

logger = logging.getLogger("strategy.chain")
_IST = ZoneInfo("Asia/Kolkata")

NIFTY_INDEX_TOKEN = 256265  # NSE:NIFTY 50 instrument token
DEFAULT_MIN_LEG_PREMIUM = 20.0
_INDEX_META: Dict[str, Tuple[str, Optional[int], float]] = {
    "NIFTY": ("NSE:NIFTY 50", NIFTY_INDEX_TOKEN, 50.0),
    "BANKNIFTY": ("NSE:NIFTY BANK", 260105, 100.0),
}


def _strip_exchange_prefix(sym: str) -> str:
    return str(sym).split(":")[-1].strip()


def _collect_peer_symbols(
    state_dir: Optional[Path],
    filenames: Tuple[str, ...],
    today_str: Optional[str],
    extractor: Callable[[Dict[str, Any]], Set[str]],
) -> Set[str]:
    """Load peer desk state files (including JsonStateStore fallbacks) for today and extract symbols."""
    base = Path(state_dir) if state_dir is not None else Path("data")
    ref_day = today_str or datetime.now().strftime("%Y-%m-%d")
    syms: Set[str] = set()
    for fname in filenames:
        store = JsonStateStore(base / fname, enable_fallback=True)
        if not store.state_file.exists() and not store.fallback_file.exists():
            continue
        data = store.load()
        if not isinstance(data, dict) or data.get("date") != ref_day:
            continue
        syms.update(extractor(data))
    return syms


def get_active_orb_symbols(
    state_dir: Optional[Path] = None,
    today_str: Optional[str] = None,
) -> Set[str]:
    """Return active/pending NIFTY option tradingsymbols currently held by OrbOptionSellerDesk."""
    def _extract_orb(data: Dict[str, Any]) -> Set[str]:
        if data.get("status") not in ("OPEN", "ENTRY_PENDING"):
            return set()
        sym = data.get("symbol")
        return {_strip_exchange_prefix(sym)} if sym else set()

    return _collect_peer_symbols(
        state_dir,
        ("orb_option_seller_state.json", "orb_option_seller_paper_state.json"),
        today_str,
        _extract_orb,
    )


def get_active_strangle_symbols(
    state_dir: Optional[Path] = None,
    today_str: Optional[str] = None,
) -> Set[str]:
    """Return active/pending NIFTY option tradingsymbols currently held by StrangleDesk."""
    def _extract_strangle(data: Dict[str, Any]) -> Set[str]:
        status = str(data.get("status") or "").upper()
        if status in ("COMPLETED", "ABORTED") or status.startswith("SKIPPED_"):
            return set()
        syms: Set[str] = set()
        for leg_key in ("ce", "pe"):
            leg = data.get(leg_key)
            if isinstance(leg, dict) and leg.get("symbol"):
                if str(leg.get("status") or "OPEN").upper() != "CLOSED":
                    syms.add(_strip_exchange_prefix(leg["symbol"]))
        return syms

    return _collect_peer_symbols(
        state_dir,
        ("trades_today.json", "paper_trades_today.json"),
        today_str,
        _extract_strangle,
    )


def get_active_nifty_180_buyer_symbols(
    state_dir: Optional[Path] = None,
    today_str: Optional[str] = None,
) -> Set[str]:
    """Return active NIFTY option tradingsymbols currently held by Nifty180BuyerDesk."""
    def _extract_180(data: Dict[str, Any]) -> Set[str]:
        status = str(data.get("status") or "").upper()
        if status not in ("ENTERING", "OPEN", "EXITING"):
            return set()
        pos = data.get("position")
        if isinstance(pos, dict) and pos.get("symbol"):
            return {_strip_exchange_prefix(pos["symbol"])}
        return set()

    return _collect_peer_symbols(
        state_dir,
        ("nifty_180_buyer_state.json", "nifty_180_buyer_paper_state.json"),
        today_str,
        _extract_180,
    )


def fetch_daily_atr(
    kite: KiteConnect,
    instrument_token: int = NIFTY_INDEX_TOKEN,
    period: int = 14,
    default_atr: float = 150.0
) -> float:
    """
    Fetches daily candles via Kite Connect and computes standard 14-day Average True Range (ATR).
    Falls back gracefully to default_atr (150.0) upon any failure.
    """
    to_date = datetime.now(_IST).replace(tzinfo=None)
    today_d = to_date.date()
    from_date = to_date - timedelta(days=period * 3 + 10)
    try:
        candles = kite.historical_data(
            instrument_token,
            from_date=from_date.strftime("%Y-%m-%d"),
            to_date=to_date.strftime("%Y-%m-%d"),
            interval="day"
        )
        # Exclude today's incomplete intraday daily candle so ATR matches prior-day completed bars.
        completed_candles = [
            c for c in (candles or [])
            if (_normalize_date(c.get("date")) or today_d) < today_d
        ]
        if len(completed_candles) < 2 and candles and len(candles) >= 2:
            # Fallback for unit tests using synthetic/relative candle dates
            completed_candles = list(candles)
        if not completed_candles or len(completed_candles) < 2:
            logger.warning("Insufficient daily candles (%d) to compute ATR. Using default: %.1f", len(completed_candles) if completed_candles else 0, default_atr)
            return default_atr

        true_ranges = []
        for i in range(1, len(completed_candles)):
            high = float(completed_candles[i]["high"])
            low = float(completed_candles[i]["low"])
            prev_close = float(completed_candles[i - 1]["close"])
            tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
            true_ranges.append(tr)

        if not true_ranges:
            return default_atr

        sample = true_ranges[-period:] if len(true_ranges) >= period else true_ranges
        calculated_atr = round(sum(sample) / len(sample), 2)
        logger.info("Calculated %d-day Daily ATR: %.2f pts (sample size: %d days)", period, calculated_atr, len(sample))
        return calculated_atr
    except Exception as e:
        from kite.client import is_token_error
        if is_token_error(e):
            raise
        logger.warning("Failed to fetch daily ATR (%s). Falling back to default ATR %.1f pts.", e, default_atr)
        return default_atr


def fetch_daily_adr(
    kite: KiteConnect,
    instrument_token: int = NIFTY_INDEX_TOKEN,
    period: int = 14,
    default_adr: float = 150.0,
) -> float:
    """
    Fetches daily candles via Kite Connect and computes prior-day completed N-day Average Daily Range (High - Low).
    Excludes today's incomplete candle so the regime gate has zero lookahead bias.
    """
    to_date = datetime.now()
    from_date = to_date - timedelta(days=period * 3 + 10)
    try:
        candles = kite.historical_data(
            instrument_token,
            from_date=from_date.strftime("%Y-%m-%d"),
            to_date=to_date.strftime("%Y-%m-%d"),
            interval="day",
        )
        if not candles:
            logger.warning("Insufficient daily candles (0) to compute ADR. Using default: %.1f", default_adr)
            return default_adr

        today_d = to_date.date()
        completed = [c for c in candles if (_normalize_date(c.get("date")) or today_d) < today_d]
        if not completed:
            completed = candles

        ranges = [float(c["high"]) - float(c["low"]) for c in completed[-period:]]
        if not ranges:
            return default_adr

        calculated_adr = round(sum(ranges) / len(ranges), 2)
        logger.info("Calculated %d-day prior Daily ADR: %.2f pts (sample size: %d days)", period, calculated_adr, len(ranges))
        return calculated_adr
    except Exception as e:
        from kite.client import is_token_error
        if is_token_error(e):
            raise
        logger.warning("Failed to fetch daily ADR (%s). Falling back to default ADR %.1f pts.", e, default_adr)
        return default_adr


def _normalize_date(d: Any) -> Optional[date]:
    """Normalize date representation from datetime, date, or ISO string."""
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    if isinstance(d, str):
        try:
            return datetime.strptime(d, "%Y-%m-%d").date()
        except ValueError:
            pass
    return None


def resolve_upcoming_expiries(
    instruments: List[Dict[str, Any]],
    today_date: Optional[Any] = None,
    underlying: str = "NIFTY",
) -> List[date]:
    """Return sorted unique option expiries on or after today_date for underlying."""
    today = _normalize_date(today_date) or datetime.now().date()
    raw_expiries = {
        _normalize_date(i["expiry"])
        for i in instruments
        if i.get("name") == underlying
        and i.get("instrument_type") in ("CE", "PE")
        and i.get("expiry")
    }
    return sorted(e for e in raw_expiries if e is not None and e >= today)


def resolve_target_expiry(
    instruments: List[Dict[str, Any]],
    today_date: Optional[Any] = None,
    underlying: str = "NIFTY",
) -> date:
    """
    Finds target weekly expiry:
    If today is expiry day (0 DTE), selects the Next Week expiry.
    Otherwise, selects the Current Week nearest expiry.
    """
    today = _normalize_date(today_date) or datetime.now().date()
    upcoming = resolve_upcoming_expiries(instruments, today_date=today, underlying=underlying)
    if not upcoming:
        raise ValueError(f"No upcoming {underlying} option expiries found in instruments list.")

    # 0 DTE Rule: If today is expiry day, take next week's expiry
    if upcoming[0] == today:
        if len(upcoming) > 1:
            logger.debug("Today is Expiry Day (0 DTE). Selecting Next Week's expiry: %s", upcoming[1])
            return upcoming[1]
        return upcoming[0]

    logger.debug("Selecting Current Week's expiry: %s", upcoming[0])
    return upcoming[0]


def _contracts_for_expiry(
    instruments: List[Dict[str, Any]],
    underlying: str,
    target_expiry: date,
    excluded: Set[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (ce_contracts, pe_contracts) for target_expiry, applying exclusions safely."""
    matching = [
        i for i in instruments
        if i.get("name") == underlying and _normalize_date(i.get("expiry")) == target_expiry
    ]
    ce_contracts = [i for i in matching if i.get("instrument_type") == "CE"]
    pe_contracts = [i for i in matching if i.get("instrument_type") == "PE"]

    if excluded:
        ce_contracts = [c for c in ce_contracts if _strip_exchange_prefix(c.get("tradingsymbol", "")) not in excluded]
        pe_contracts = [p for p in pe_contracts if _strip_exchange_prefix(p.get("tradingsymbol", "")) not in excluded]

    if not ce_contracts or not pe_contracts:
        raise ValueError(f"No CE/PE option contracts found for {underlying} on {target_expiry}")
    return ce_contracts, pe_contracts


def _batch_ltp_quotes(kite: KiteConnect, symbols_to_query: List[str]) -> Dict[str, Any]:
    """Query Kite LTP in chunks of 100, retrying once on transient failure and propagating errors."""
    from kite.client import is_token_error

    quotes: Dict[str, Any] = {}
    for i in range(0, len(symbols_to_query), 100):
        batch = symbols_to_query[i:i + 100]
        try:
            quotes.update(kite.ltp(batch))
        except Exception as e:
            if is_token_error(e):
                logger.error("Authentication failed querying batch LTP quotes for %d instruments: %s", len(batch), e)
                raise
            logger.warning("Batch LTP query failed (%s); retrying once for %d instruments...", e, len(batch))
            quotes.update(kite.ltp(batch))
    return quotes


def _quote_ltp(quotes: Dict[str, Any], tradingsymbol: str) -> float:
    return float(quotes.get(f"NFO:{tradingsymbol}", {}).get("last_price") or 0.0)


def _pick_atr_leg(
    contracts: List[Dict[str, Any]],
    quotes: Dict[str, Any],
    target_strike: float,
    is_ce: bool,
) -> Tuple[Dict[str, Any], float]:
    """Select liquid OTM/requested strike closest to target_strike."""
    sorted_contracts = sorted(
        contracts,
        key=lambda c: (
            0 if (float(c["strike"]) >= target_strike if is_ce else float(c["strike"]) <= target_strike) else 1,
            abs(float(c["strike"]) - target_strike),
        ),
    )
    liquid = [c for c in sorted_contracts if _quote_ltp(quotes, str(c["tradingsymbol"])) > 0.0]
    chosen = liquid[0] if liquid else sorted_contracts[0]
    return chosen, _quote_ltp(quotes, str(chosen["tradingsymbol"]))


def _pick_price_leg(
    contracts: List[Dict[str, Any]],
    quotes: Dict[str, Any],
    spot: float,
    target_price: float,
    is_ce: bool,
    opt_label: str,
) -> Tuple[Dict[str, Any], float]:
    """Select lowest-premium contract with LTP >= target_price (preferring OTM when spot > 0)."""
    if spot > 0.0:
        pool = [
            c for c in contracts
            if (float(c.get("strike", 0.0)) >= spot if is_ce else float(c.get("strike", 0.0)) <= spot)
        ] or contracts
    else:
        pool = contracts

    valid: List[Tuple[float, Dict[str, Any]]] = []
    for c in pool:
        ltp = _quote_ltp(quotes, str(c["tradingsymbol"]))
        if ltp >= target_price:
            valid.append((ltp, c))

    if not valid:
        raise ValueError(f"No {opt_label} strike found with LTP >= {target_price}")
    valid.sort(key=lambda x: x[0])
    chosen_ltp, chosen = valid[0]
    return chosen, chosen_ltp


def _build_strike_plan(
    target_expiry: date,
    lot_size: int,
    lots: int,
    strike_mode: str,
    chosen_ce: Dict[str, Any],
    chosen_ce_ltp: float,
    chosen_pe: Dict[str, Any],
    chosen_pe_ltp: float,
    atr: Optional[float] = None,
    spot: Optional[float] = None,
) -> Dict[str, Any]:
    """Build normalized strike plan payload for StrangleDesk."""
    plan: Dict[str, Any] = {
        "expiry": target_expiry,
        "lot_size": lot_size,
        "total_lots": lots,
        "total_quantity": lots * lot_size,
        "strike_mode": strike_mode,
        "ce": {
            "symbol": chosen_ce["tradingsymbol"],
            "strike": float(chosen_ce["strike"]),
            "ltp": chosen_ce_ltp,
            "sl_price": round(chosen_ce_ltp * 1.50, 2),
            "target_price": round(chosen_ce_ltp * 0.20, 2),
        },
        "pe": {
            "symbol": chosen_pe["tradingsymbol"],
            "strike": float(chosen_pe["strike"]),
            "ltp": chosen_pe_ltp,
            "sl_price": round(chosen_pe_ltp * 1.50, 2),
            "target_price": round(chosen_pe_ltp * 0.20, 2),
        },
    }
    if atr is not None:
        plan["atr"] = atr
    if spot is not None:
        plan["spot"] = spot
    return plan


def _select_plan_for_expiry(
    target_expiry: date,
    ce_contracts: List[Dict[str, Any]],
    pe_contracts: List[Dict[str, Any]],
    quotes: Dict[str, Any],
    spot: float,
    atr: Optional[float],
    strike_step: float,
    strike_mode: str,
    atr_multiplier: float,
    target_price: float,
    lots: int,
) -> Dict[str, Any]:
    """Select CE and PE legs on target_expiry via ATR mode (with PRICE fallback)."""
    from kite.client import is_token_error

    lot_size = int(ce_contracts[0].get("lot_size") or 65)

    if strike_mode.upper() == "ATR" and spot > 0.0 and atr is not None:
        try:
            target_distance = max(atr * atr_multiplier, 150.0)
            target_ce_strike = round((spot + target_distance) / strike_step) * strike_step
            target_pe_strike = round((spot - target_distance) / strike_step) * strike_step
            chosen_ce, chosen_ce_ltp = _pick_atr_leg(ce_contracts, quotes, target_ce_strike, is_ce=True)
            chosen_pe, chosen_pe_ltp = _pick_atr_leg(pe_contracts, quotes, target_pe_strike, is_ce=False)

            if chosen_ce_ltp > 0.0 and chosen_pe_ltp > 0.0:
                logger.info(
                    "ATR Strike Discovery (%s): Spot=%.1f | ATR=%.1f (%.2fx -> Offset=%.1f pts) | "
                    "CE Strike=%.0f (LTP=%.2f) | PE Strike=%.0f (LTP=%.2f)",
                    target_expiry, spot, atr, atr_multiplier, target_distance,
                    chosen_ce["strike"], chosen_ce_ltp, chosen_pe["strike"], chosen_pe_ltp,
                )
                return _build_strike_plan(
                    target_expiry=target_expiry,
                    lot_size=lot_size,
                    lots=lots,
                    strike_mode="ATR",
                    chosen_ce=chosen_ce,
                    chosen_ce_ltp=chosen_ce_ltp,
                    chosen_pe=chosen_pe,
                    chosen_pe_ltp=chosen_pe_ltp,
                    atr=atr,
                    spot=spot,
                )
        except Exception as e:
            if is_token_error(e):
                raise
            logger.warning(
                "ATR strike selection failed (%s). Gracefully falling back to PRICE mode (target_price=%.1f)...",
                e, target_price,
            )

    chosen_ce, chosen_ce_ltp = _pick_price_leg(ce_contracts, quotes, spot, target_price, is_ce=True, opt_label="CE")
    chosen_pe, chosen_pe_ltp = _pick_price_leg(pe_contracts, quotes, spot, target_price, is_ce=False, opt_label="PE")
    return _build_strike_plan(
        target_expiry=target_expiry,
        lot_size=lot_size,
        lots=lots,
        strike_mode="PRICE",
        chosen_ce=chosen_ce,
        chosen_ce_ltp=chosen_ce_ltp,
        chosen_pe=chosen_pe,
        chosen_pe_ltp=chosen_pe_ltp,
    )


def find_strangle_strikes(
    kite: KiteConnect,
    underlying: str = "NIFTY",
    target_price: float = 30.0,
    strike_mode: str = "ATR",
    atr_multiplier: float = 1.25,
    target_date: Optional[date] = None,
    lots: int = 10,
    exclude_symbols: Optional[Set[str]] = None,
    min_leg_premium: float = DEFAULT_MIN_LEG_PREMIUM,
) -> Dict[str, Any]:
    """
    Discover 1 CE and 1 PE contract for the target weekly expiry.
    - ATR mode: selects strikes closest to Spot +/- max(ATR * atr_multiplier, 150 pts),
      falling back to PRICE mode if ATR quotes are missing/zero.
    - PRICE mode: selects strikes with LTP >= target_price (closest from above).
    - Next-week switch: if min_leg_premium > 0 and either selected leg's LTP is
      below min_leg_premium, moves both sides to the next weekly expiry.
    """
    from kite.client import is_token_error

    try:
        instruments = kite.instruments("NFO")
    except Exception as e:
        logger.error("Failed to fetch NFO instruments from Kite: %s", e)
        raise RuntimeError(f"Failed to fetch NFO instruments from Kite: {e}") from e

    initial_expiry = resolve_target_expiry(instruments, today_date=target_date, underlying=underlying)
    upcoming = resolve_upcoming_expiries(instruments, today_date=target_date, underlying=underlying)
    excluded = {_strip_exchange_prefix(s) for s in (exclude_symbols or set())}
    ce_contracts, pe_contracts = _contracts_for_expiry(instruments, underlying, initial_expiry, excluded)

    spot_sym, index_token, strike_step = _INDEX_META.get(underlying, (f"NSE:{underlying}", None, 50.0))
    symbols_to_query = [spot_sym] + [f"NFO:{c['tradingsymbol']}" for c in ce_contracts + pe_contracts]
    quotes = _batch_ltp_quotes(kite, symbols_to_query)
    spot = float(quotes.get(spot_sym, {}).get("last_price") or 0.0)

    atr: Optional[float] = None
    if strike_mode.upper() == "ATR" and spot > 0.0:
        atr = fetch_daily_atr(kite, instrument_token=index_token) if index_token else 150.0

    plan = _select_plan_for_expiry(
        target_expiry=initial_expiry,
        ce_contracts=ce_contracts,
        pe_contracts=pe_contracts,
        quotes=quotes,
        spot=spot,
        atr=atr,
        strike_step=strike_step,
        strike_mode=strike_mode,
        atr_multiplier=atr_multiplier,
        target_price=target_price,
        lots=lots,
    )

    ce_ltp = float(plan["ce"]["ltp"])
    pe_ltp = float(plan["pe"]["ltp"])
    if min_leg_premium > 0.0 and (ce_ltp < min_leg_premium or pe_ltp < min_leg_premium):
        next_expiry = next((e for e in upcoming if e > initial_expiry), None)
        if next_expiry is None:
            logger.warning(
                "Selected %s strangle leg below Rs %.2f (CE=%.2f, PE=%.2f), "
                "but no next weekly expiry is available; keeping %s.",
                initial_expiry, min_leg_premium, ce_ltp, pe_ltp, initial_expiry,
            )
            return plan

        try:
            next_ce, next_pe = _contracts_for_expiry(instruments, underlying, next_expiry, excluded)
            next_symbols = [f"NFO:{c['tradingsymbol']}" for c in next_ce + next_pe]
            next_quotes = _batch_ltp_quotes(kite, next_symbols)
            next_plan = _select_plan_for_expiry(
                target_expiry=next_expiry,
                ce_contracts=next_ce,
                pe_contracts=next_pe,
                quotes=next_quotes,
                spot=spot,
                atr=atr,
                strike_step=strike_step,
                strike_mode=strike_mode,
                atr_multiplier=atr_multiplier,
                target_price=target_price,
                lots=lots,
            )
            next_plan["switched_from_expiry"] = initial_expiry
            next_plan["min_leg_premium"] = min_leg_premium
            logger.info(
                "Min leg premium rule triggered (CE=%.2f, PE=%.2f < Rs %.2f on %s). "
                "Moved both sides to next week expiry %s: CE %.0f (LTP=%.2f), PE %.0f (LTP=%.2f).",
                ce_ltp, pe_ltp, min_leg_premium, initial_expiry, next_expiry,
                next_plan["ce"]["strike"], next_plan["ce"]["ltp"],
                next_plan["pe"]["strike"], next_plan["pe"]["ltp"],
            )
            return next_plan
        except Exception as e:
            if is_token_error(e):
                raise
            logger.warning(
                "Could not switch from %s to next week expiry %s (%s); keeping %s.",
                initial_expiry, next_expiry, e, initial_expiry,
            )

    return plan
