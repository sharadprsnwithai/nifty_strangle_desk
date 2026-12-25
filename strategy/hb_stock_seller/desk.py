"""Unified Bull High-Beta Short Put + Bear NIFTY Call Credit Spread Trading Desk."""
from __future__ import annotations

from datetime import date, datetime, timedelta
import logging
import time as time_mod
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple, cast
from zoneinfo import ZoneInfo

import numpy as np

from kite.client import ensure_kite_session, get_kite_client, is_token_error
from notifications.formatters import (
    format_hb_bear_spread_entry,
    format_hb_bear_spread_exit,
    format_hb_stock_already_flat,
    format_hb_stock_earnings_skip,
    format_hb_stock_entry,
    format_hb_stock_error,
    format_hb_stock_exit,
    format_hb_stock_partial,
    format_hb_stock_reconciled,
    format_hb_stock_regime_skip,
    format_hb_stock_universe_refresh,
    format_hb_stock_unresolved,
    format_state_fallback_warning,
)
from strategy.broker_utils import compute_net_position_from_rows
from strategy.costs import calculate_long_option_costs, calculate_trade_costs
from strategy.earnings_calendar import EarningsCalendarManager
from strategy.event_calendar import event_day_name
from strategy.hb_stock_seller.executor import HbStockExecutor, URGENT_EXIT_REASONS
from strategy.hb_stock_seller.models import (
    BearCallSpreadPosition,
    HbStockDeskState,
    HbStockSellerConfig,
    ShortPutPosition,
    UniverseSnapshot,
    UniverseStock,
)
from strategy.hb_stock_seller.order_ops import apply_cumulative_exit_fill
from strategy.hb_stock_seller.sectors import KNOWN_FNO_SECTORS
from strategy.hb_stock_seller.signals import (
    BearCallSpreadCandidate,
    DailySignalSnapshot,
    INDIA_VIX_SYMBOL,
    INDIA_VIX_TOKEN,
    NIFTY_50_SYMBOL,
    PutOptionCandidate,
    compute_daily_and_weekly_indicators,
    estimate_put_iv,
    evaluate_nifty_ema50_gate,
    evaluate_nifty_ema_state,
    evaluate_vix_spike_gate,
    extract_bid_ask_oi,
    extract_raw_depth_quote,
    select_4otm_put_contract,
    select_nifty_bear_call_spread,
)
from strategy.hb_stock_seller.spread_executor import BearSpreadExecutor
from strategy.hb_stock_seller.universe import HighBetaUniverseManager
from strategy.holidays import is_market_open
from strategy.indicators import NIFTY_INDEX_TOKEN
from strategy.ledger import append_trade_ledger
from strategy.order_manager import OrderManager
from strategy.protocols import MarginEstimator, OrderExecutionPort, PositionBook, QuoteFeed
from strategy.state_store import JsonStateStore

logger = logging.getLogger("strategy.hb_stock_seller.desk")
_IST = ZoneInfo("Asia/Kolkata")


class AlertNotifier(Protocol):
    """Minimal alert notification port decoupled from concrete transport classes."""

    def send_message(self, message: str) -> Any: ...


def _parse_hhmm(hhmm: str) -> Tuple[int, int]:
    parts = str(hhmm).strip().split(":")
    return int(parts[0]), int(parts[1])


def _is_spoof_ask_spike(raw_bid: float, raw_ask: float, ltp: float) -> bool:
    """Detect wide or unbacked thin-book ask quotes when LTP/bid contradicts an extreme ask."""
    if raw_ask > 0 and ltp > 0:
        if raw_bid <= 0 and raw_ask > ltp * 1.50:
            return True
        if raw_bid > 0:
            spread_vs_bid = (raw_ask - raw_bid) / raw_bid
            if spread_vs_bid > 1.0 and ltp < raw_ask * 0.70:
                return True
    return False


def _resolve_leg_quote(quote_payload: Any, ltp_payload: Any) -> Tuple[float, float, float]:
    """Return ``(bid, ask, ltp)`` after invalidating stale depth quotes >1% away from LTP."""
    raw_bid, raw_ask, q_ltp, _ = extract_raw_depth_quote(quote_payload if isinstance(quote_payload, dict) else {})
    ltp_fallback = float((ltp_payload or {}).get("last_price") or 0.0) if isinstance(ltp_payload, dict) else 0.0
    if ltp_fallback > 0 and q_ltp > 0 and abs(ltp_fallback - q_ltp) > 0.01 * max(ltp_fallback, q_ltp):
        return 0.0, 0.0, ltp_fallback
    return raw_bid, raw_ask, (q_ltp if q_ltp > 0 else ltp_fallback)


def _close_remaining_put_at_fallback(pos: ShortPutPosition, close_qty: int, fallback_px: float) -> None:
    """Blend remaining unclosed Put short contracts using cumulative exit math."""
    if close_qty <= 0:
        if pos.exit_price <= 0:
            pos.exit_price = fallback_px
        return
    new_tot, new_avg, _ = apply_cumulative_exit_fill(
        pos.exit_filled_qty, pos.exit_price, close_qty, fallback_px
    )
    pos.exit_filled_qty = new_tot
    pos.exit_price = new_avg
    pos.filled_qty = max(0, pos.filled_qty - close_qty)


def _sync_bear_leg_external_qty(sp: BearCallSpreadPosition, b_short: int, b_long: int) -> None:
    """Reconcile remaining open short/long spread quantities against broker net rows cleanly."""
    rem_short = max(0, sp.short_filled_qty - sp.short_exit_filled_qty)
    if b_short < rem_short:
        s_tot, s_avg, _ = apply_cumulative_exit_fill(
            sp.short_exit_filled_qty,
            sp.short_exit_price,
            rem_short - b_short,
            sp.last_short_ask or sp.short_entry_price,
        )
        sp.short_exit_filled_qty = s_tot
        sp.short_exit_price = s_avg
    elif b_short > rem_short:
        sp.short_filled_qty = sp.short_exit_filled_qty + b_short
    elif sp.short_exit_price <= 0 and sp.short_exit_filled_qty == 0 and b_short == 0:
        sp.short_exit_price = sp.last_short_ask or sp.short_entry_price

    rem_long = max(0, sp.long_filled_qty - sp.long_exit_filled_qty)
    if b_long < rem_long:
        l_tot, l_avg, _ = apply_cumulative_exit_fill(
            sp.long_exit_filled_qty,
            sp.long_exit_price,
            rem_long - b_long,
            sp.last_long_bid or sp.long_entry_price,
        )
        sp.long_exit_filled_qty = l_tot
        sp.long_exit_price = l_avg
    elif b_long > rem_long:
        sp.long_filled_qty = sp.long_exit_filled_qty + b_long
    elif sp.long_exit_price <= 0 and sp.long_exit_filled_qty == 0 and b_long == 0:
        sp.long_exit_price = sp.last_long_bid or sp.long_entry_price


class HbStockSellerDesk:
    """Single-desk regime-adaptive equity & index credit seller within shared NRML margin."""

    def __init__(
        self,
        config: HbStockSellerConfig,
        kite: Optional[QuoteFeed] = None,
        order_manager: Optional[OrderExecutionPort] = None,
        notifier: Optional[AlertNotifier] = None,
        state_store: Optional[JsonStateStore] = None,
        earnings_manager: Optional[EarningsCalendarManager] = None,
        universe_manager: Optional[HighBetaUniverseManager] = None,
        executor: Optional[HbStockExecutor] = None,
        spread_executor: Optional[BearSpreadExecutor] = None,
        nse_instruments: Optional[Sequence[Dict[str, Any]]] = None,
        nfo_instruments: Optional[Sequence[Dict[str, Any]]] = None,
        now_fn: Optional[Callable[[], datetime]] = None,
        sleep_fn: Callable[[float], Any] = time_mod.sleep,
        session_refresher: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.config = config
        self.notifier = notifier
        self.now_fn = now_fn or (lambda: datetime.now(_IST))
        self.sleep_fn = sleep_fn
        self._session_refresher = session_refresher or (
            lambda client: ensure_kite_session(client, force_login=False)
        )

        if config.mode == "LIVE" and kite is None:
            kite = get_kite_client()
        self.kite: Optional[QuoteFeed] = kite

        self.store = state_store or JsonStateStore(
            config.state_file, enable_fallback=True, on_fallback=self._on_state_fallback
        )
        raw_state = self.store.load()
        self.state = HbStockDeskState.from_dict(raw_state) if isinstance(raw_state, dict) else HbStockDeskState()
        self.state.mode = config.mode

        if order_manager is None:
            slice_path = Path(config.state_file).parent / "hb_stock_seller_sliced_orders.json"
            order_manager = OrderManager(
                mode=config.mode, kite=cast(Any, self.kite), product=config.product, slice_state_file=slice_path
            )
        self.order_manager: OrderExecutionPort = order_manager

        self.executor = executor or HbStockExecutor(
            order_manager=self.order_manager,
            config=config,
            state_persist_fn=self._save_state,
        )
        self.spread_executor = spread_executor or BearSpreadExecutor(
            order_manager=self.order_manager,
            config=config,
            state_persist_fn=self._save_state,
        )
        self.universe_manager = universe_manager or HighBetaUniverseManager(
            kite=cast(QuoteFeed, self.kite),
            config=config,
        )
        self.earnings_manager = earnings_manager or EarningsCalendarManager(config.earnings_file)

        self._cached_nse: List[Dict[str, Any]] = list(nse_instruments) if nse_instruments is not None else []
        self._cached_nfo: List[Dict[str, Any]] = list(nfo_instruments) if nfo_instruments is not None else []
        self._inst_loaded_date: Optional[date] = None
        self._universe_snap: Optional[UniverseSnapshot] = None
        self._reconcile_empty_polls: Dict[str, int] = {}
        self._nifty_hist_cache: Optional[Tuple[date, List[Dict[str, Any]]]] = None
        self._vix_hist_cache: Optional[Tuple[date, List[Dict[str, Any]]]] = None
        self._daily_hist_cache: Dict[Tuple[int, date], List[Dict[str, Any]]] = {}
        self._last_earnings_refresh_date: str = ""
        self._last_earnings_alert_date: str = ""
        self._last_regime_skip_date: str = ""

    def _on_state_fallback(self, primary: Path, err: Exception, fallback: Path) -> None:
        self._notify(format_state_fallback_warning(primary, err, fallback))

    def _save_state(self) -> None:
        store = getattr(self, "store", None)
        if store is not None:
            store.save(self.state.to_dict())

    def _notify(self, html_msg: str) -> None:
        notifier = getattr(self, "notifier", None)
        if notifier is not None:
            try:
                notifier.send_message(html_msg)
            except Exception as exc:
                logger.warning("[HB-STOCK-DESK] Telegram send failed: %s", exc)

    def _now_ist(self) -> datetime:
        fn = getattr(self, "now_fn", None) or (lambda: datetime.now(_IST))
        dt = fn()
        return dt.replace(tzinfo=_IST) if dt.tzinfo is None else dt.astimezone(_IST)

    def _apply_refreshed_kite(self, refreshed: Any) -> None:
        if refreshed is None:
            return
        self.kite = refreshed
        if hasattr(self.order_manager, "kite"):
            setattr(self.order_manager, "kite", refreshed)
        univ = getattr(self, "universe_manager", None)
        if univ is not None and hasattr(univ, "kite"):
            univ.kite = refreshed

    def _call_kite(self, op_desc: str, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except Exception as exc:
            if not is_token_error(exc):
                raise
            logger.warning("[HB-STOCK-DESK] Token error on %s; refreshing Kite session...", op_desc)
            refresher = getattr(self, "_session_refresher", None) or (
                lambda client: ensure_kite_session(client, force_login=False)
            )
            refreshed = refresher(self.kite)
            self._apply_refreshed_kite(refreshed)
            return fn()

    def _is_in_entry_window(self, now_ist: datetime) -> bool:
        sh, sm = _parse_hhmm(self.config.entry_time_ist)
        eh, em = _parse_hhmm(self.config.entry_cutoff_ist)
        hm = (now_ist.hour, now_ist.minute)
        return (sh, sm) <= hm <= (eh, em)

    def _ensure_instruments(self, today: date) -> None:
        if not hasattr(self, "_cached_nse"):
            self._cached_nse = []
        if not hasattr(self, "_cached_nfo"):
            self._cached_nfo = []
        if getattr(self, "_inst_loaded_date", None) == today and self._cached_nfo:
            return
        if self.kite is None:
            return
        if not self._cached_nse or getattr(self, "_inst_loaded_date", None) != today:
            try:
                nse = self._call_kite("instruments(NSE)", lambda: cast(QuoteFeed, self.kite).instruments("NSE"))
                if isinstance(nse, list) and nse:
                    self._cached_nse = nse
            except Exception as exc:
                if is_token_error(exc):
                    raise
                logger.warning("[HB-STOCK-DESK] Failed loading NSE instruments: %s", exc)
        if not self._cached_nfo or getattr(self, "_inst_loaded_date", None) != today:
            try:
                nfo = self._call_kite("instruments(NFO)", lambda: cast(QuoteFeed, self.kite).instruments("NFO"))
                if isinstance(nfo, list) and nfo:
                    self._cached_nfo = nfo
            except Exception as exc:
                if is_token_error(exc):
                    raise
                logger.warning("[HB-STOCK-DESK] Failed loading NFO instruments: %s", exc)
        self._inst_loaded_date = today

    def _get_universe(self, today: date) -> Optional[UniverseSnapshot]:
        univ_mgr = getattr(self, "universe_manager", None)
        if univ_mgr is None:
            return getattr(self, "_universe_snap", None)
        cached = univ_mgr.load_cached()
        was_stale = univ_mgr.is_stale(cached, today)
        snap = univ_mgr.get_or_refresh(
            today=today,
            nse_instruments=getattr(self, "_cached_nse", None) or None,
            nfo_instruments=getattr(self, "_cached_nfo", None) or None,
        )
        self._universe_snap = snap
        if was_stale and snap.stocks:
            top_syms = ", ".join(f"{s.symbol}({s.beta60:.2f})" for s in snap.stocks[:5])
            self._notify(format_hb_stock_universe_refresh(len(snap.stocks), f"Top 5: {top_syms}"))
        return snap

    def _refresh_earnings_once(self, today: date, symbols: Sequence[str]) -> None:
        if not self.config.check_earnings or not symbols:
            return
        t_iso = today.isoformat()
        if getattr(self, "_last_earnings_refresh_date", "") == t_iso:
            return
        try:
            self.earnings_manager.refresh_for_symbols(symbols=list(symbols), today_date=today)
            self._last_earnings_refresh_date = t_iso
        except Exception as exc:
            logger.warning("[HB-STOCK-DESK] Earnings refresh failed: %s", exc)

    def _fetch_daily_history(self, token: int, today: date, days: int = 380) -> List[Dict[str, Any]]:
        cache = getattr(self, "_daily_hist_cache", None)
        if cache is None:
            cache = {}
            self._daily_hist_cache = cache
        cache_key = (token, today)
        if cache_key in cache:
            return cache[cache_key]
        if self.kite is None:
            return []
        from_s = (today - timedelta(days=days)).strftime("%Y-%m-%d")
        to_s = today.strftime("%Y-%m-%d")
        rows = self._call_kite(
            f"historical_data({token})",
            lambda: cast(QuoteFeed, self.kite).historical_data(token, from_s, to_s, "day"),
        )
        norm = list(rows) if isinstance(rows, list) else []
        cache[cache_key] = norm
        return norm

    def _get_nifty_regime_state(self, today: date, live_nifty_spot: Optional[float] = None) -> Tuple[float, float, float]:
        cached = getattr(self, "_nifty_hist_cache", None)
        if cached is None or cached[0] != today:
            rows = self._fetch_daily_history(NIFTY_INDEX_TOKEN, today, days=150)
            self._nifty_hist_cache = (today, rows)
        else:
            rows = cached[1]
        return evaluate_nifty_ema_state(rows, today, live_nifty_spot=live_nifty_spot, fast_period=20, slow_period=50)

    def _get_vix_gate(
        self, today: date, live_vix: Optional[float], max_level: float, spike_ratio: float
    ) -> Tuple[bool, float, float]:
        cached = getattr(self, "_vix_hist_cache", None)
        if cached is None or cached[0] != today:
            rows = self._fetch_daily_history(INDIA_VIX_TOKEN, today, days=40)
            self._vix_hist_cache = (today, rows)
        else:
            rows = cached[1]
        return evaluate_vix_spike_gate(rows, today, live_vix=live_vix, max_level=max_level, spike_ratio=spike_ratio)

    def _used_margin_rs(self) -> float:
        puts_m = sum(
            p.est_margin_rs for p in self.state.positions.values() if p.status not in ("CLOSED", "ABORTED")
        )
        spreads_map = getattr(self.state, "bear_spreads", None) or {}
        bear_m = sum(
            s.est_margin_rs for s in spreads_map.values() if s.status not in ("CLOSED", "ABORTED")
        )
        return float(puts_m + bear_m)

    def _remaining_margin_rs(self) -> float:
        if self.config.max_total_margin_rs <= 0:
            return float("inf")
        return max(0.0, self.config.max_total_margin_rs - self._used_margin_rs())

    def _estimate_candidate_margin_rs(
        self,
        candidate: PutOptionCandidate,
        qty: Optional[int] = None,
        spot: float = 0.0,
    ) -> float:
        eff_qty = int(qty) if qty is not None else (candidate.lot_size * self.config.lots_per_stock)
        if isinstance(self.kite, MarginEstimator):
            try:
                res = self._call_kite(
                    f"order_margins({candidate.opt_tsym})",
                    lambda: cast(MarginEstimator, self.kite).order_margins(
                        [
                            {
                                "exchange": "NFO",
                                "tradingsymbol": candidate.opt_tsym.split(":", 1)[-1],
                                "transaction_type": "SELL",
                                "variety": "regular",
                                "product": self.config.product,
                                "order_type": "LIMIT",
                                "quantity": eff_qty,
                                "price": candidate.bid,
                            }
                        ]
                    ),
                )
                if isinstance(res, list) and res and isinstance(res[0], dict):
                    tot = float(res[0].get("total") or 0.0)
                    if tot > 0:
                        return round(tot, 2)
            except Exception as exc:
                if is_token_error(exc):
                    raise
                logger.warning("[HB-STOCK-DESK] Put margin API fallback for %s: %s", candidate.underlying, exc)
        ref_spot = spot if spot > 0 else candidate.strike
        return round(ref_spot * eff_qty * self.config.nrml_margin_pct, 2)

    def _estimate_put_margin_rs(self, candidate: PutOptionCandidate) -> float:
        return self._estimate_candidate_margin_rs(candidate)

    def _estimate_bear_spread_margin_rs(self, candidate: BearCallSpreadCandidate, lots: int) -> float:
        qty = max(1, lots) * candidate.lot_size
        legs = [
            {
                "exchange": "NFO",
                "tradingsymbol": candidate.long_tsym.split(":", 1)[-1],
                "transaction_type": "BUY",
                "variety": "regular",
                "product": self.config.product,
                "order_type": "LIMIT",
                "quantity": qty,
                "price": candidate.long_ask,
            },
            {
                "exchange": "NFO",
                "tradingsymbol": candidate.short_tsym.split(":", 1)[-1],
                "transaction_type": "SELL",
                "variety": "regular",
                "product": self.config.product,
                "order_type": "LIMIT",
                "quantity": qty,
                "price": candidate.short_bid,
            },
        ]
        basket_fn = getattr(self.kite, "basket_order_margins", None) if self.kite is not None else None
        if callable(basket_fn):
            try:
                b_res = self._call_kite(
                    f"basket_order_margins(BEAR:{candidate.underlying}x{lots})",
                    lambda: cast(Any, self.kite).basket_order_margins(legs),
                )
                if isinstance(b_res, dict):
                    final_tot = float((b_res.get("final") or {}).get("total") or 0.0)
                    init_tot = float((b_res.get("initial") or {}).get("total") or 0.0)
                    hedged_m = final_tot if final_tot > 0 else init_tot
                    if hedged_m > 0:
                        return round(hedged_m, 2)
            except Exception as exc:
                if is_token_error(exc):
                    raise
                logger.warning("[HB-STOCK-DESK] Basket margin API fallback for %s: %s", candidate.underlying, exc)
        if isinstance(self.kite, MarginEstimator):
            try:
                res = self._call_kite(
                    f"order_margins(BEAR:{candidate.underlying}x{lots})",
                    lambda: cast(MarginEstimator, self.kite).order_margins(legs),
                )
                if isinstance(res, list) and res:
                    total_m = sum(float(r.get("total") or 0.0) for r in res if isinstance(r, dict))
                    if total_m > 0:
                        return round(total_m, 2)
            except Exception as exc:
                if is_token_error(exc):
                    raise
                logger.warning("[HB-STOCK-DESK] Spread margin API fallback for %s: %s", candidate.underlying, exc)
        width = max(candidate.long_strike - candidate.short_strike, 50.0)
        return round(width * qty, 2)

    def _record_closed_put(
        self,
        pos: ShortPutPosition,
        exit_reason: str,
        now_ist: datetime,
        remove_active: bool = True,
    ) -> float:
        qty = pos.exit_filled_qty if pos.exit_filled_qty > 0 else pos.filled_qty
        cost_info = calculate_trade_costs(
            entry_price=max(0.0, pos.entry_price),
            exit_price=max(0.0, pos.exit_price),
            quantity=max(0, qty),
            slippage_per_share=0.0,
        )
        net_pnl = float(cost_info["net_pnl"])
        costs = float(cost_info["total_costs"])
        hold_days = 0
        try:
            if pos.entry_time:
                hold_days = max(0, (now_ist.date() - datetime.fromisoformat(pos.entry_time).date()).days)
        except ValueError:
            hold_days = 0

        trade_rec = {
            "desk": "HB_STOCK_SELLER",
            "date": now_ist.date().isoformat(),
            "mode": self.config.mode,
            "direction": "SHORT_PE",
            "underlying": pos.underlying,
            "instrument": pos.opt_tsym,
            "lots": pos.lots,
            "qty": qty,
            "quantity": qty,
            "entry_time": pos.entry_time,
            "exit_time": pos.exit_time or now_ist.isoformat(),
            "entry_price": pos.entry_price,
            "exit_price": pos.exit_price,
            "reason": exit_reason,
            "exit_reason": exit_reason,
            "costs": costs,
            "realized_pnl": net_pnl,
        }
        self.state.closed_trades.append(trade_rec)
        append_trade_ledger(
            {
                "date": trade_rec["date"],
                "desk": "HB_STOCK_SELLER",
                "mode": self.config.mode,
                "direction": "SHORT_PE",
                "instrument": pos.opt_tsym,
                "lots": pos.lots,
                "quantity": qty,
                "entry_time": pos.entry_time,
                "exit_time": trade_rec["exit_time"],
                "entry_price": pos.entry_price,
                "exit_price": pos.exit_price,
                "why_taken": f"Beta={pos.beta60:.2f} | WkRSI={pos.weekly_rsi:.1f} | hv20={pos.entry_hv20:.4f} | iv={pos.entry_iv:.4f}",
                "exit_reason": exit_reason,
                "realized_pnl": net_pnl,
            },
            ledger_path=Path(self.config.ledger_file),
        )
        if remove_active:
            self.state.positions.pop(pos.underlying, None)
        self._save_state()
        self._notify(
            format_hb_stock_exit(
                self.config.mode,
                pos.underlying,
                exit_reason,
                pos.opt_tsym,
                qty,
                pos.entry_price,
                pos.exit_price,
                net_pnl,
                costs,
                hold_days,
            )
        )
        return net_pnl

    def _record_closed_bear_spread(
        self,
        sp: BearCallSpreadPosition,
        exit_reason: str,
        now_ist: datetime,
        remove_active: bool = True,
    ) -> float:
        qty = sp.short_exit_filled_qty if sp.short_exit_filled_qty > 0 else sp.short_filled_qty
        long_qty = sp.long_exit_filled_qty if sp.long_exit_filled_qty > 0 else sp.long_filled_qty
        short_c = (
            calculate_trade_costs(max(0.0, sp.short_entry_price), max(0.0, sp.short_exit_price), qty, 0.0)
            if qty > 0
            else {"net_pnl": 0.0, "total_costs": 0.0}
        )
        long_c = (
            calculate_long_option_costs(max(0.0, sp.long_entry_price), max(0.0, sp.long_exit_price), long_qty, 0.0)
            if long_qty > 0
            else {"net_pnl": 0.0, "total_costs": 0.0}
        )
        net_pnl = round(float(short_c["net_pnl"]) + float(long_c["net_pnl"]), 2)
        costs = round(float(short_c["total_costs"]) + float(long_c["total_costs"]), 2)
        exit_debit = round(max(0.0, sp.short_exit_price - sp.long_exit_price), 2) if qty > 0 else round(sp.long_exit_price, 2)
        report_qty = qty if qty > 0 else long_qty
        hold_days = 0
        try:
            if sp.entry_time:
                hold_days = max(0, (now_ist.date() - datetime.fromisoformat(sp.entry_time).date()).days)
        except ValueError:
            hold_days = 0

        inst_label = f"{sp.short_tsym}/{sp.long_tsym}"
        trade_rec = {
            "desk": "HB_STOCK_SELLER_BEAR",
            "date": now_ist.date().isoformat(),
            "mode": self.config.mode,
            "direction": "BEAR_CALL_SPREAD",
            "underlying": sp.underlying,
            "instrument": inst_label,
            "lots": sp.lots,
            "qty": report_qty,
            "quantity": report_qty,
            "entry_time": sp.entry_time,
            "exit_time": sp.exit_time or now_ist.isoformat(),
            "entry_price": sp.entry_credit,
            "exit_price": exit_debit,
            "reason": exit_reason,
            "exit_reason": exit_reason,
            "costs": costs,
            "realized_pnl": net_pnl,
        }
        self.state.closed_trades.append(trade_rec)
        append_trade_ledger(
            {
                "date": trade_rec["date"],
                "desk": "HB_STOCK_SELLER_BEAR",
                "mode": self.config.mode,
                "direction": "BEAR_CALL_SPREAD",
                "instrument": inst_label,
                "lots": sp.lots,
                "quantity": report_qty,
                "entry_time": sp.entry_time,
                "exit_time": trade_rec["exit_time"],
                "entry_price": sp.entry_credit,
                "exit_price": exit_debit,
                "why_taken": f"NIFTY<{sp.entry_ema50:.0f}&{sp.entry_ema20:.0f} VIX={sp.entry_vix:.1f}",
                "exit_reason": exit_reason,
                "realized_pnl": net_pnl,
            },
            ledger_path=Path(self.config.ledger_file),
        )
        if remove_active:
            self.state.bear_spreads.pop(sp.underlying, None)
        self._save_state()
        self._notify(
            format_hb_bear_spread_exit(
                self.config.mode,
                sp.underlying,
                exit_reason,
                sp.short_tsym,
                sp.long_tsym,
                report_qty,
                sp.entry_credit,
                exit_debit,
                net_pnl,
                costs,
                hold_days,
            )
        )
        return net_pnl

    def _recover_interrupted_positions(self, now_ist: datetime) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        kite_live = self.kite if self.config.mode == "LIVE" else None
        for sym in list(self.state.positions.keys()):
            pos = self.state.positions[sym]
            if pos.status in ("CLOSED", "ABORTED"):
                continue
            if not (pos.unresolved_order_id or pos.status in ("ENTERING", "EXITING")):
                continue
            res = self.executor.recover_interrupted_position(pos, kite=kite_live, state=self.state)
            if pos.status == "CLOSED":
                pnl = self._record_closed_put(pos, pos.pending_exit_reason or "RECOVER_EXIT", now_ist)
                events.append({"underlying": sym, "opt_tsym": pos.opt_tsym, "action": "EXITED", "reason": pos.pending_exit_reason or "RECOVER_EXIT", "pnl": pnl})
            elif pos.status == "ABORTED":
                self.state.positions.pop(sym, None)
                self._save_state()
                events.append({"underlying": sym, "opt_tsym": pos.opt_tsym, "action": "ENTRY_ABORTED_RECONCILED"})
            elif res.unresolved:
                self._notify(format_hb_stock_unresolved(self.config.mode, pos.unresolved_order_side or pos.status, pos.opt_tsym, res.message))
                events.append({"underlying": sym, "opt_tsym": pos.opt_tsym, "action": "UNRESOLVED", "detail": res.message})

        spreads_map = getattr(self.state, "bear_spreads", None) or {}
        if spreads_map and hasattr(self, "spread_executor"):
            for sym in list(spreads_map.keys()):
                sp = spreads_map[sym]
                if sp.status in ("CLOSED", "ABORTED"):
                    continue
                if not (
                    sp.unresolved_order_id
                    or sp.status in ("ENTERING_HEDGE", "ENTERING_SHORT", "EXITING_SHORT", "EXITING_LONG")
                ):
                    continue
                res_s = self.spread_executor.recover_interrupted_spread(sp, kite=kite_live)
                if sp.status == "CLOSED":
                    pnl = self._record_closed_bear_spread(sp, sp.pending_exit_reason or "RECOVER_EXIT", now_ist)
                    events.append({"underlying": sym, "opt_tsym": sp.short_tsym, "action": sp.pending_exit_reason or "RECOVER_EXIT", "pnl": pnl})
                elif sp.status == "ABORTED":
                    if sp.long_exit_filled_qty > 0 or sp.short_exit_filled_qty > 0:
                        reason = sp.pending_exit_reason or "ABORT_RECONCILED"
                        pnl = self._record_closed_bear_spread(sp, reason, now_ist)
                        events.append({"underlying": sym, "opt_tsym": sp.short_tsym, "action": "BEAR_ENTRY_ABORTED_RECONCILED", "reason": reason, "pnl": pnl})
                    else:
                        self.state.bear_spreads.pop(sym, None)
                        self._save_state()
                        events.append({"underlying": sym, "opt_tsym": sp.short_tsym, "action": "BEAR_ENTRY_ABORTED_RECONCILED"})
                elif res_s.unresolved:
                    self._notify(format_hb_stock_unresolved(self.config.mode, sp.unresolved_order_side or sp.status, sp.short_tsym, res_s.message))
        return events

    def _reconcile_live_positions(self, now_ist: Optional[datetime] = None) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        now_ist = now_ist or self._now_ist()
        if self.config.mode != "LIVE" or not isinstance(self.kite, PositionBook):
            return events
        has_open_put = any(p.status == "OPEN" and not p.unresolved_order_id for p in self.state.positions.values())
        spreads_map = getattr(self.state, "bear_spreads", None) or {}
        has_open_bear = any(s.status == "OPEN" and not s.unresolved_order_id for s in spreads_map.values())
        if not (has_open_put or has_open_bear):
            return events
        if not hasattr(self, "_reconcile_empty_polls"):
            self._reconcile_empty_polls = {}
        pos_book = self._call_kite("positions", lambda: cast(PositionBook, self.kite).positions())
        if not isinstance(pos_book, dict) or pos_book.get("net") is None:
            return events
        net_rows = pos_book.get("net") or []

        if not net_rows:
            cnt = self._reconcile_empty_polls.get("_ALL_NET_", 0) + 1
            self._reconcile_empty_polls["_ALL_NET_"] = cnt
            if cnt < 2:
                logger.warning("[HB-STOCK-DESK] Broker net positions empty (%d/2); deferring clear.", cnt)
                return events
            self._reconcile_empty_polls.pop("_ALL_NET_", None)
            for sym in list(self.state.positions.keys()):
                pos = self.state.positions[sym]
                if pos.status == "OPEN" and not pos.unresolved_order_id:
                    _close_remaining_put_at_fallback(pos, pos.filled_qty, pos.last_opt_ltp or pos.entry_price)
                    pos.exit_time = now_ist.isoformat()
                    pos.status = "CLOSED"
                    reason = pos.pending_exit_reason or "RECONCILED_FLAT"
                    pnl = self._record_closed_put(pos, reason, now_ist)
                    events.append({"underlying": sym, "opt_tsym": pos.opt_tsym, "action": "EXITED", "reason": reason, "qty": pos.exit_filled_qty, "pnl": pnl})
                    self._notify(format_hb_stock_reconciled(sym, pos.opt_tsym, "0 qty across 2 consecutive polls; cleared local state."))
            for sym in list(spreads_map.keys()):
                sp = spreads_map[sym]
                if sp.status == "OPEN" and not sp.unresolved_order_id:
                    _sync_bear_leg_external_qty(sp, 0, 0)
                    sp.exit_time = now_ist.isoformat()
                    sp.status = "CLOSED"
                    reason = sp.pending_exit_reason or "RECONCILED_FLAT"
                    pnl = self._record_closed_bear_spread(sp, reason, now_ist)
                    events.append({"underlying": sym, "opt_tsym": sp.short_tsym, "action": "EXITED", "reason": reason, "qty": sp.short_exit_filled_qty, "pnl": pnl})
                    self._notify(format_hb_stock_reconciled(sym, sp.short_tsym, "0 qty across 2 consecutive polls; cleared spread state."))
            return events

        self._reconcile_empty_polls.pop("_ALL_NET_", None)
        for sym in list(self.state.positions.keys()):
            pos = self.state.positions[sym]
            if pos.status != "OPEN" or pos.unresolved_order_id:
                continue
            broker_net, _ = compute_net_position_from_rows(net_rows, pos.opt_tsym, side="SHORT")
            if broker_net == 0:
                _close_remaining_put_at_fallback(pos, pos.filled_qty, pos.last_opt_ltp or pos.entry_price)
                pos.exit_time = now_ist.isoformat()
                pos.status = "CLOSED"
                reason = pos.pending_exit_reason or "RECONCILED_FLAT"
                pnl = self._record_closed_put(pos, reason, now_ist)
                events.append({"underlying": sym, "opt_tsym": pos.opt_tsym, "action": "EXITED", "reason": reason, "qty": pos.exit_filled_qty, "pnl": pnl})
                self._notify(format_hb_stock_reconciled(sym, pos.opt_tsym, f"closed externally at broker (net={broker_net})."))
            elif broker_net != pos.filled_qty:
                old_q = pos.filled_qty
                if broker_net < old_q:
                    _close_remaining_put_at_fallback(pos, old_q - broker_net, pos.last_opt_ltp or pos.entry_price)
                else:
                    pos.filled_qty = broker_net
                pos.lots = max(1, (pos.filled_qty + pos.exit_filled_qty) // max(1, pos.lot_size))
                self._save_state()
                self._notify(format_hb_stock_reconciled(sym, pos.opt_tsym, f"qty synced {old_q} -> {pos.filled_qty}."))

        for sym in list(spreads_map.keys()):
            sp = spreads_map[sym]
            if sp.status != "OPEN" or sp.unresolved_order_id:
                continue
            b_short, _ = compute_net_position_from_rows(net_rows, sp.short_tsym, side="SHORT")
            b_long, _ = compute_net_position_from_rows(net_rows, sp.long_tsym, side="LONG")
            rem_short_local = max(0, sp.short_filled_qty - sp.short_exit_filled_qty)
            rem_long_local = max(0, sp.long_filled_qty - sp.long_exit_filled_qty)
            if b_short == 0 and b_long == 0:
                _sync_bear_leg_external_qty(sp, 0, 0)
                sp.exit_time = now_ist.isoformat()
                sp.status = "CLOSED"
                reason = sp.pending_exit_reason or "RECONCILED_FLAT"
                pnl = self._record_closed_bear_spread(sp, reason, now_ist)
                events.append({"underlying": sym, "opt_tsym": sp.short_tsym, "action": "EXITED", "reason": reason, "qty": sp.short_exit_filled_qty, "pnl": pnl})
                self._notify(format_hb_stock_reconciled(sym, sp.short_tsym, "both spread legs flat externally at broker."))
            elif b_short == 0 and b_long > 0:
                _sync_bear_leg_external_qty(sp, 0, b_long)
                sp.status = "EXITING_LONG"
                sp.pending_exit_reason = "ORPHAN_LONG_CLEANUP"
                self._save_state()
                self._notify(format_hb_stock_reconciled(sym, sp.long_tsym, f"short leg flat externally with {b_long} long remaining; exiting orphan wing."))
                res = self.spread_executor.exit_bear_spread(
                    sp, short_ask=0.0, long_bid=sp.last_long_bid or sp.long_entry_price, reason="ORPHAN_LONG_CLEANUP", kite=self.kite
                )
                if res.status == "ALREADY_FLAT" or (res.success and sp.status in ("CLOSED", "ABORTED")):
                    pnl = self._record_closed_bear_spread(sp, "ORPHAN_LONG_CLEANUP", now_ist)
                    events.append({"underlying": sym, "opt_tsym": sp.long_tsym, "action": "ORPHAN_LONG_CLEANUP", "pnl": pnl})
                elif res.unresolved:
                    self._notify(format_hb_stock_unresolved(self.config.mode, "EXIT", sp.long_tsym, res.message))
                    events.append({"underlying": sym, "opt_tsym": sp.long_tsym, "action": "EXIT_UNRESOLVED"})
            elif b_short > b_long:
                _sync_bear_leg_external_qty(sp, b_short, b_long)
                sp.lots = max(1, sp.short_filled_qty // max(1, sp.lot_size))
                sp.pending_exit_reason = "UNHEDGED_SHORT_EMERGENCY"
                self._save_state()
                self._notify(
                    format_hb_stock_reconciled(
                        sym,
                        sp.short_tsym,
                        f"long hedge missing/reduced at broker (short={b_short}, long={b_long}); emergency short exit.",
                    )
                )
                res = self.spread_executor.exit_bear_spread(
                    sp,
                    short_ask=0.0,
                    long_bid=sp.last_long_bid or sp.long_entry_price,
                    reason="UNHEDGED_SHORT_EMERGENCY",
                    kite=self.kite,
                )
                if res.status == "ALREADY_FLAT" or (res.success and sp.status in ("CLOSED", "ABORTED")):
                    pnl = self._record_closed_bear_spread(sp, "UNHEDGED_SHORT_EMERGENCY", now_ist)
                    events.append({"underlying": sym, "opt_tsym": sp.short_tsym, "action": "UNHEDGED_SHORT_EMERGENCY", "pnl": pnl})
                elif res.unresolved:
                    self._notify(format_hb_stock_unresolved(self.config.mode, "EXIT", sp.short_tsym, res.message))
                    events.append({"underlying": sym, "opt_tsym": sp.short_tsym, "action": "EXIT_UNRESOLVED"})
            elif b_short != rem_short_local or b_long != rem_long_local:
                _sync_bear_leg_external_qty(sp, b_short, b_long)
                sp.lots = max(1, sp.short_filled_qty // max(1, sp.lot_size))
                self._save_state()
                self._notify(format_hb_stock_reconciled(sym, sp.short_tsym, f"spread qty synced rem_short {rem_short_local}->{b_short} rem_long={rem_long_local}->{b_long}."))
        return events

    def _ltp_batch(self, symbols: Sequence[str]) -> Dict[str, Any]:
        clean = [s for s in dict.fromkeys(symbols) if s]
        if not clean or self.kite is None:
            return {}
        ltp_fn = getattr(self.kite, "ltp", None)
        if not callable(ltp_fn):
            return {}
        raw = self._call_kite(f"ltp({len(clean)} syms)", lambda: cast(Any, self.kite).ltp(clean))
        return dict(raw) if isinstance(raw, dict) else {}

    def _quote_batch(self, symbols: Sequence[str]) -> Dict[str, Any]:
        clean = [s for s in dict.fromkeys(symbols) if s]
        if not clean or self.kite is None:
            return {}
        quote_fn = getattr(self.kite, "quote", None)
        if not callable(quote_fn):
            return {}
        try:
            raw = self._call_kite(f"quote({len(clean)} syms)", lambda: quote_fn(clean))
            return dict(raw) if isinstance(raw, dict) else {}
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning("[HB-STOCK-DESK] Transient quote() failure (%s); falling back gracefully.", exc)
            return {}

    def _monitor_open_positions(self, now_ist: datetime) -> List[Dict[str, Any]]:
        exited: List[Dict[str, Any]] = []
        active = {sym: p for sym, p in self.state.positions.items() if p.status == "OPEN" and not p.unresolved_order_id}
        if not active:
            return exited
        spot_syms = [f"NSE:{sym}" for sym in active]
        opt_syms = [pos.opt_tsym for pos in active.values()]
        ltps = self._ltp_batch(spot_syms + opt_syms)
        quotes = self._quote_batch(opt_syms)
        today = now_ist.date()
        in_eod_check = (now_ist.hour, now_ist.minute) >= _parse_hhmm(self.config.entry_time_ist)
        kite_live = self.kite if self.config.mode == "LIVE" else None

        for sym, pos in list(active.items()):
            opt_payload = quotes.get(pos.opt_tsym) or quotes.get(pos.opt_tsym.split(":", 1)[-1]) or {}
            spot_ltp_payload = ltps.get(f"NSE:{sym}") or {}
            opt_ltp_payload = ltps.get(pos.opt_tsym) or ltps.get(pos.opt_tsym.split(":", 1)[-1]) or {}
            live_spot = float(spot_ltp_payload.get("last_price") or pos.last_spot or pos.entry_spot or 0.0)
            if live_spot > 0:
                pos.last_spot = live_spot

            raw_bid, raw_ask, raw_ltp = _resolve_leg_quote(opt_payload, opt_ltp_payload)
            spoof_spike = _is_spoof_ask_spike(raw_bid, raw_ask, raw_ltp)
            if spoof_spike:
                buyback_px = raw_ltp
            elif raw_ask > 0:
                buyback_px = raw_ask
            elif raw_bid > 0:
                buyback_px = max(raw_bid, raw_ltp)
            else:
                buyback_px = raw_ltp
            if buyback_px > 0:
                pos.last_opt_ltp = buyback_px
            pos.last_checked_at = now_ist.isoformat()

            exit_reason = pos.pending_exit_reason
            if not exit_reason:
                exit_reason = self._evaluate_put_exit_reason(pos, buyback_px, raw_ask, raw_bid, live_spot, today, in_eod_check)
            if not exit_reason:
                self._save_state()
                continue

            pos.pending_exit_reason = exit_reason
            pre_exit_qty = pos.filled_qty
            ask_for_exit = raw_ask if (raw_ask > 0 and not spoof_spike) else (buyback_px or pos.last_opt_ltp or pos.entry_price)
            res = self.executor.exit_short_put(pos, self.state, ask_for_exit, exit_reason, kite_live)
            if res.status == "ALREADY_FLAT":
                _close_remaining_put_at_fallback(pos, pre_exit_qty, pos.last_opt_ltp or pos.entry_price)
                qty_flat = pos.exit_filled_qty
                est_pnl = round((pos.entry_price - pos.exit_price) * qty_flat, 2)
                pos.exit_time = pos.exit_time or now_ist.isoformat()
                pos.status = "CLOSED"
                old_notifier = getattr(self, "notifier", None)
                try:
                    self.notifier = None  # Avoid sending duplicate normal exit alert
                    self._record_closed_put(pos, exit_reason, now_ist)
                finally:
                    self.notifier = old_notifier
                self._notify(format_hb_stock_already_flat(sym, pos.opt_tsym, exit_reason, est_pnl))
                exited.append({"symbol": sym, "underlying": sym, "opt_tsym": pos.opt_tsym, "reason": exit_reason, "qty": qty_flat, "action": "ALREADY_FLAT"})
            elif res.success and pos.status == "CLOSED":
                qty_closed = pos.exit_filled_qty if pos.exit_filled_qty > 0 else pre_exit_qty
                pnl = self._record_closed_put(pos, exit_reason, now_ist)
                exited.append({"symbol": sym, "underlying": sym, "opt_tsym": pos.opt_tsym, "reason": exit_reason, "qty": qty_closed, "action": "EXITED", "pnl": pnl})
            elif res.unresolved:
                self._notify(format_hb_stock_unresolved(self.config.mode, "EXIT", pos.opt_tsym, res.message))
                exited.append({"symbol": sym, "underlying": sym, "opt_tsym": pos.opt_tsym, "reason": exit_reason, "qty": pos.exit_filled_qty, "action": "EXIT_UNRESOLVED"})
            elif pos.exit_filled_qty > 0 and res.status == "PARTIAL":
                self._notify(format_hb_stock_partial(self.config.mode, "EXIT", pos.opt_tsym, pos.exit_filled_qty, pos.target_qty))
        return exited

    def _evaluate_put_exit_reason(
        self,
        pos: ShortPutPosition,
        buyback_px: float,
        raw_ask: float,
        raw_bid: float,
        live_spot: float,
        today: date,
        in_eod_check: bool,
    ) -> str:
        # Priority: PREM_SL -> PRE_EXPIRY -> EARNINGS_PREEXIT -> TP -> TRAIL_LOCK -> EMA20_CLOSE
        if (
            self.config.prem_sl_mult > 1.0
            and pos.entry_price > 0
            and buyback_px >= pos.entry_price * self.config.prem_sl_mult
        ):
            return "PREM_SL"

        if pos.expiry:
            try:
                exp_d = date.fromisoformat(pos.expiry[:10])
                dte_t = int(np.busday_count(today, exp_d))
                if dte_t <= self.config.exit_dte:
                    return "PRE_EXPIRY"
            except ValueError:
                pass

        if self.config.check_earnings:
            should_ex, _ = self.earnings_manager.should_exit_position(pos.underlying, today, self.config.earnings_exit_days)
            if should_ex:
                return "EARNINGS_EXIT"

        if pos.entry_price > 0 and buyback_px > 0:
            cur_profit_pct = (pos.entry_price - buyback_px) / pos.entry_price
            if cur_profit_pct > pos.max_profit_pct:
                pos.max_profit_pct = round(cur_profit_pct, 4)
            if cur_profit_pct >= self.config.tp_credit_pct:
                return f"TP_{int(round(self.config.tp_credit_pct * 100))}PCT"
            if (
                self.config.trail_lock_trigger_pct > 0
                and pos.max_profit_pct >= self.config.trail_lock_trigger_pct
                and cur_profit_pct <= self.config.trail_lock_floor_pct
            ):
                return "TRAIL_LOCK"

        if in_eod_check and live_spot > 0:
            ema20_low = pos.ema20_low
            tok = pos.nse_token
            if tok <= 0:
                u_norm = pos.underlying.upper()
                for inst in getattr(self, "_cached_nse", []) or []:
                    if (
                        str(inst.get("tradingsymbol", "")).strip().upper() == u_norm
                        and str(inst.get("instrument_type", "")).strip().upper() == "EQ"
                        and str(inst.get("segment", "")).strip().upper() == "NSE"
                    ):
                        tok = int(inst.get("instrument_token") or 0)
                        if tok > 0:
                            pos.nse_token = tok
                            break
            if tok > 0:
                hist = self._fetch_daily_history(tok, today)
                snap = compute_daily_and_weekly_indicators(hist, self.config, today, live_spot=live_spot)
                if snap is not None and snap.ema20_low > 0:
                    ema20_low = snap.ema20_low
                    pos.ema20_low = ema20_low
                    pos.ema20_high = snap.ema20_high
                    pos.ema200 = snap.ema200
            if ema20_low > 0 and live_spot < ema20_low:
                return "EMA20_LOW_SL"
        return ""

    def _monitor_bear_spreads(self, now_ist: datetime) -> List[Dict[str, Any]]:
        exited: List[Dict[str, Any]] = []
        active = {sym: sp for sym, sp in self.state.bear_spreads.items() if sp.status == "OPEN" and not sp.unresolved_order_id}
        if not active:
            return exited
        opt_syms: List[str] = []
        for sp in active.values():
            opt_syms.extend([sp.short_tsym, sp.long_tsym])
        ltps = self._ltp_batch([NIFTY_50_SYMBOL] + opt_syms)
        quotes = self._quote_batch(opt_syms)
        today = now_ist.date()
        in_eod_check = (now_ist.hour, now_ist.minute) >= _parse_hhmm(self.config.entry_time_ist)
        kite_live = self.kite if self.config.mode == "LIVE" else None
        live_nifty = float((ltps.get(NIFTY_50_SYMBOL) or {}).get("last_price") or 0.0)

        for sym, sp in list(active.items()):
            s_pay = quotes.get(sp.short_tsym) or quotes.get(sp.short_tsym.split(":", 1)[-1]) or {}
            l_pay = quotes.get(sp.long_tsym) or quotes.get(sp.long_tsym.split(":", 1)[-1]) or {}
            s_ltp_pay = ltps.get(sp.short_tsym) or ltps.get(sp.short_tsym.split(":", 1)[-1]) or {}
            l_ltp_pay = ltps.get(sp.long_tsym) or ltps.get(sp.long_tsym.split(":", 1)[-1]) or {}
            s_bid, s_ask, s_ltp = _resolve_leg_quote(s_pay, s_ltp_pay)
            l_bid, l_ask, l_ltp = _resolve_leg_quote(l_pay, l_ltp_pay)

            s_spoof = _is_spoof_ask_spike(s_bid, s_ask, s_ltp)
            if s_spoof:
                eff_short = s_ltp
            elif s_ask > 0:
                eff_short = s_ask
            elif s_bid > 0:
                eff_short = max(s_bid, s_ltp)
            else:
                eff_short = s_ltp

            l_thin_bid = l_ltp > 0 and l_bid > 0 and (l_ltp - l_bid) > 0.5 * l_ltp and (l_ask <= 0 or l_ask >= l_ltp)
            eff_long = l_ltp if (l_bid <= 0 or l_thin_bid) else l_bid
            has_long_data = l_bid > 0 or l_ask > 0 or l_ltp > 0
            has_quotes = eff_short > 0 and has_long_data
            cur_spread_val = round(max(0.0, eff_short - eff_long), 2) if has_quotes else -1.0

            if eff_short > 0:
                sp.last_short_ask = eff_short
            if eff_long > 0:
                sp.last_long_bid = eff_long
            if cur_spread_val >= 0:
                sp.last_spread_val = cur_spread_val
            if live_nifty > 0:
                sp.last_spot = live_nifty
            sp.last_checked_at = now_ist.isoformat()

            exit_reason = sp.pending_exit_reason
            if not exit_reason:
                exit_reason = self._evaluate_bear_exit_reason(sp, cur_spread_val, live_nifty, today, in_eod_check)
            if not exit_reason:
                self._save_state()
                continue

            sp.pending_exit_reason = exit_reason
            res = self.spread_executor.exit_bear_spread(
                sp,
                short_ask=eff_short or sp.last_short_ask or sp.short_entry_price,
                long_bid=eff_long or sp.last_long_bid or sp.long_entry_price,
                reason=exit_reason,
                kite=kite_live,
            )
            if res.status == "ALREADY_FLAT":
                if eff_short > 0:
                    sp.last_short_ask = eff_short
                if eff_long > 0:
                    sp.last_long_bid = eff_long
                _sync_bear_leg_external_qty(sp, 0, 0)
                qty_flat = sp.short_exit_filled_qty if sp.short_exit_filled_qty > 0 else sp.short_filled_qty
                sp.exit_time = sp.exit_time or now_ist.isoformat()
                sp.status = "CLOSED"
                old_notifier = getattr(self, "notifier", None)
                try:
                    self.notifier = None
                    est_pnl = self._record_closed_bear_spread(sp, exit_reason, now_ist)
                finally:
                    self.notifier = old_notifier
                self._notify(format_hb_stock_already_flat(sym, f"{sp.short_tsym}/{sp.long_tsym}", exit_reason, est_pnl))
                exited.append({"symbol": sym, "underlying": sym, "reason": exit_reason, "qty": qty_flat, "action": "ALREADY_FLAT", "pnl": est_pnl})
            elif res.success and sp.status == "CLOSED":
                pnl = self._record_closed_bear_spread(sp, exit_reason, now_ist)
                exited.append({"symbol": sym, "underlying": sym, "reason": exit_reason, "qty": sp.short_exit_filled_qty or sp.short_filled_qty, "action": "EXITED", "pnl": pnl})
            elif res.unresolved:
                self._notify(format_hb_stock_unresolved(self.config.mode, "EXIT", sp.short_tsym, res.message))
                exited.append({"symbol": sym, "underlying": sym, "reason": exit_reason, "qty": sp.short_exit_filled_qty, "action": "EXIT_UNRESOLVED"})
        return exited

    def _evaluate_bear_exit_reason(
        self,
        sp: BearCallSpreadPosition,
        cur_spread_val: float,
        live_nifty: float,
        today: date,
        in_eod_check: bool,
    ) -> str:
        # Priority: PREM_SL -> PRE_EXPIRY -> TP_50PCT -> EMA20_BREAK
        if (
            self.config.bear_sl_mult > 1.0
            and sp.entry_credit > 0
            and cur_spread_val >= 0
            and cur_spread_val >= sp.entry_credit * self.config.bear_sl_mult
        ):
            return "PREM_SL"

        if sp.expiry:
            try:
                exp_d = date.fromisoformat(sp.expiry[:10])
                if int(np.busday_count(today, exp_d)) <= self.config.bear_exit_dte:
                    return "PRE_EXPIRY"
            except ValueError:
                pass

        if sp.entry_credit > 0 and 0.0 <= cur_spread_val <= sp.entry_credit * (1.0 - self.config.bear_tp_pct):
            return "TP_50PCT"

        if in_eod_check and live_nifty > 0:
            spot, ema20, _ = self._get_nifty_regime_state(today, live_nifty_spot=live_nifty)
            if spot > 0:
                sp.last_spot = spot
            if ema20 > 0 and spot > ema20:
                return "EMA20_BREAK"
        return ""

    def _scan_and_enter(self, now_ist: datetime) -> List[Dict[str, Any]]:
        entered: List[Dict[str, Any]] = []
        today = now_ist.date()
        if self.config.skip_event_days:
            ev = event_day_name(today)
            if ev:
                logger.info("[HB-STOCK-DESK] Event day (%s); skipping all new entries today.", ev)
                return entered

        idx_ltps: Dict[str, Any] = {}
        if self.config.nifty_ema50_gate or self.config.vix_spike_block or self.config.bear_spread_enabled:
            idx_ltps = self._ltp_batch([NIFTY_50_SYMBOL, INDIA_VIX_SYMBOL])
        live_nifty = float((idx_ltps.get(NIFTY_50_SYMBOL) or {}).get("last_price") or 0.0) or None
        live_vix = float((idx_ltps.get(INDIA_VIX_SYMBOL) or {}).get("last_price") or 0.0) or None

        nifty_spot, ema20, ema50 = self._get_nifty_regime_state(today, live_nifty_spot=live_nifty)
        _, cur_vix, vix_ma5 = self._get_vix_gate(
            today, live_vix=live_vix, max_level=self.config.vix_max_level, spike_ratio=self.config.vix_spike_ratio
        )

        entered.extend(self._scan_bull_puts(now_ist, today, nifty_spot, ema50, cur_vix, vix_ma5, live_nifty, live_vix))
        if self.config.bear_spread_enabled:
            bear_ent = self._scan_bear_spread(now_ist, today, nifty_spot, ema20, ema50, live_vix)
            if bear_ent is not None:
                entered.append(bear_ent)
        return entered

    def _scan_bull_puts(
        self,
        now_ist: datetime,
        today: date,
        nifty_spot: float,
        ema50: float,
        cur_vix: float,
        vix_ma5: float,
        live_nifty: Optional[float],
        live_vix: Optional[float],
    ) -> List[Dict[str, Any]]:
        entered: List[Dict[str, Any]] = []
        skip_reasons: List[str] = []
        if self.config.nifty_ema50_gate:
            ok_ema, _, _ = evaluate_nifty_ema50_gate(
                self._fetch_daily_history(NIFTY_INDEX_TOKEN, today, days=150),
                today,
                live_nifty_spot=live_nifty,
            )
            if not ok_ema:
                skip_reasons.append(f"NIFTY {nifty_spot:.1f} <= EMA50 {ema50:.1f}")
        if self.config.vix_spike_block:
            ok_vix, vix_val, vix_ma = self._get_vix_gate(
                today, live_vix=live_vix, max_level=self.config.vix_max_level, spike_ratio=self.config.vix_spike_ratio
            )
            if not ok_vix:
                skip_reasons.append(f"VIX {vix_val:.2f} (5D MA {vix_ma:.2f})")

        if skip_reasons:
            if getattr(self, "_last_regime_skip_date", "") != today.isoformat():
                self._last_regime_skip_date = today.isoformat()
                self._notify(format_hb_stock_regime_skip(self.config.mode, skip_reasons, nifty_spot, ema50, cur_vix, vix_ma5))
            entered.append({"action": "SKIPPED_REGIME", "reasons": list(skip_reasons)})
            return entered

        open_puts = [p for p in self.state.positions.values() if p.status not in ("CLOSED", "ABORTED")]
        avail_slots = self.config.max_positions - len(open_puts)
        if avail_slots <= 0:
            return entered

        snap = self._get_universe(today)
        if snap is None or not snap.stocks:
            return entered

        closed_today = {
            str(t.get("underlying", "")).upper()
            for t in self.state.closed_trades
            if str(t.get("date", "")) == today.isoformat()
        }
        held_syms = {p.underlying for p in open_puts} | closed_today
        sector_counts: Dict[str, int] = {}
        for p in open_puts:
            sec = (p.sector or KNOWN_FNO_SECTORS.get(p.underlying, "OTHER")).upper()
            sector_counts[sec] = sector_counts.get(sec, 0) + 1

        spot_ltps = self._ltp_batch([f"NSE:{s.symbol}" for s in snap.stocks if s.symbol not in held_syms])
        ranked_signals: List[Tuple[UniverseStock, DailySignalSnapshot]] = []
        skipped_earnings: List[Tuple[str, str]] = []

        for st in snap.stocks:
            if st.symbol in held_syms:
                continue
            if self.config.check_earnings:
                avoid, ev = self.earnings_manager.should_avoid_entry(st.symbol, today, self.config.earnings_avoid_days)
                if avoid:
                    skipped_earnings.append((st.symbol, ev.result_date.isoformat() if ev else ""))
                    continue
            live_px = float((spot_ltps.get(f"NSE:{st.symbol}") or {}).get("last_price") or st.last_close or 0.0)
            hist = self._fetch_daily_history(st.nse_token, today)
            sig = compute_daily_and_weekly_indicators(hist, self.config, today, live_spot=live_px if live_px > 0 else None)
            if sig is None or not sig.entry_signal:
                continue
            ranked_signals.append((st, sig))

        if skipped_earnings and getattr(self, "_last_earnings_alert_date", "") != today.isoformat():
            self._last_earnings_alert_date = today.isoformat()
            self._notify(format_hb_stock_earnings_skip(self.config.mode, skipped_earnings))

        ranked_signals.sort(key=lambda pair: (pair[1].rank_score, pair[0].beta60), reverse=True)
        for st, sig in ranked_signals:
            if avail_slots <= 0:
                break
            sec = (st.sector or KNOWN_FNO_SECTORS.get(st.symbol, "OTHER")).upper()
            if self.config.max_per_sector > 0 and sector_counts.get(sec, 0) >= self.config.max_per_sector:
                continue

            cand, err = select_4otm_put_contract(
                self._cached_nfo,
                st.symbol,
                sig.spot,
                today,
                self.config,
                lambda syms: self._quote_batch(syms),
            )
            if cand is None:
                logger.info("[HB-STOCK-DESK] Skipped %s put: %s", st.symbol, err)
                continue

            notional_rs = cand.strike * cand.lot_size * self.config.lots_per_stock
            if self.config.max_pos_notional_rs > 0 and notional_rs > self.config.max_pos_notional_rs:
                logger.info("[HB-STOCK-DESK] Skipped %s notional Rs %.0f > cap Rs %.0f", st.symbol, notional_rs, self.config.max_pos_notional_rs)
                continue

            est_margin = self._estimate_put_margin_rs(cand)
            if self.config.max_total_margin_rs > 0 and est_margin > self._remaining_margin_rs():
                logger.info("[HB-STOCK-DESK] Skipped %s margin Rs %.0f > remaining Rs %.0f", st.symbol, est_margin, self._remaining_margin_rs())
                continue

            iv = estimate_put_iv(sig.spot, cand.strike, cand.dte_trading, cand.mid)
            pos = ShortPutPosition(
                underlying=st.symbol,
                opt_tsym=cand.opt_tsym,
                strike=cand.strike,
                expiry=cand.expiry.isoformat(),
                lot_size=cand.lot_size,
                tick_size=cand.tick_size,
                lots=self.config.lots_per_stock,
                target_qty=cand.lot_size * self.config.lots_per_stock,
                status="ENTERING",
                entry_spot=sig.spot,
                last_spot=sig.spot,
                last_opt_ltp=cand.bid,
                est_margin_rs=est_margin,
                beta60=st.beta60,
                ema20_high=sig.ema20_high,
                ema20_low=sig.ema20_low,
                ema200=sig.ema200,
                weekly_rsi=sig.weekly_rsi,
                entry_hv20=sig.hv20,
                entry_iv=iv,
                nse_token=st.nse_token,
                sector=sec,
            )
            self.state.positions[st.symbol] = pos
            res = self.executor.enter_short_put(pos, self.state, cand.bid)
            if res.unresolved:
                self._notify(format_hb_stock_unresolved(self.config.mode, "ENTRY", pos.opt_tsym, res.message))
            elif res.success and pos.status == "OPEN":
                avail_slots -= 1
                sector_counts[sec] = sector_counts.get(sec, 0) + 1
                entered.append({"symbol": st.symbol, "underlying": st.symbol, "opt_tsym": pos.opt_tsym, "qty": pos.filled_qty, "action": "ENTERED"})
                if pos.filled_qty < pos.target_qty:
                    self._notify(format_hb_stock_partial(self.config.mode, "ENTRY", pos.opt_tsym, pos.filled_qty, pos.target_qty))
                self._notify(
                    format_hb_stock_entry(
                        self.config.mode,
                        st.symbol,
                        pos.opt_tsym,
                        pos.filled_qty,
                        pos.lots,
                        pos.entry_price,
                        sig.spot,
                        sig.ema20_high,
                        sig.ema200,
                        sig.weekly_rsi,
                        st.beta60,
                        cand.dte_trading,
                        pos.expiry,
                        otm_pct=self.config.otm_pct,
                    )
                )
            else:
                self.state.positions.pop(st.symbol, None)
                self._save_state()
        return entered

    def _scan_bear_spread(
        self,
        now_ist: datetime,
        today: date,
        nifty_spot: float,
        ema20: float,
        ema50: float,
        live_vix: Optional[float],
    ) -> Optional[Dict[str, Any]]:
        u_key = self.config.bear_underlying.split(":")[-1].strip().upper()
        active_bear = [
            s for s in self.state.bear_spreads.values() if s.status not in ("CLOSED", "ABORTED")
        ]
        closed_bear_today = any(
            str(t.get("desk", "")) == "HB_STOCK_SELLER_BEAR" and str(t.get("date", "")) == today.isoformat()
            for t in self.state.closed_trades
        )
        if active_bear or closed_bear_today:
            return None
        if ema20 <= 0 or ema50 <= 0 or not (nifty_spot < ema50 and nifty_spot < ema20):
            return None

        vix_ok, cur_vix, _ = self._get_vix_gate(
            today,
            live_vix=live_vix,
            max_level=self.config.bear_vix_max_level,
            spike_ratio=self.config.bear_vix_spike_ratio,
        )
        if not vix_ok:
            logger.info("[HB-STOCK-BEAR] VIX gate blocked Bear Call Spread (VIX=%.2f).", cur_vix)
            return None

        cand, err = select_nifty_bear_call_spread(
            self._cached_nfo,
            nifty_spot,
            today,
            self.config,
            lambda syms: self._quote_batch(syms),
        )
        if cand is None:
            logger.info("[HB-STOCK-BEAR] Candidate skipped: %s", err)
            return None

        rem_margin = self._remaining_margin_rs()
        margin_1lot = self._estimate_bear_spread_margin_rs(cand, lots=1)
        if margin_1lot <= 0:
            return None
        max_fit = int(rem_margin // margin_1lot) if self.config.max_total_margin_rs > 0 else self.config.bear_lots
        chosen_lots = min(self.config.bear_lots, max_fit)
        if chosen_lots < 1:
            logger.info(
                "[HB-STOCK-BEAR] Insufficient shared margin for Bear Call Spread: need Rs %.0f/lot, remaining Rs %.0f.",
                margin_1lot, rem_margin,
            )
            return None

        est_margin = self._estimate_bear_spread_margin_rs(cand, lots=chosen_lots)
        if self.config.max_total_margin_rs > 0 and est_margin > rem_margin:
            chosen_lots = max(1, chosen_lots - 1)
            est_margin = self._estimate_bear_spread_margin_rs(cand, lots=chosen_lots)
            if est_margin > rem_margin:
                logger.info("[HB-STOCK-BEAR] Shared margin tight even at %d lots (need Rs %.0f > %.0f).", chosen_lots, est_margin, rem_margin)
                return None

        spread = BearCallSpreadPosition(
            underlying=u_key,
            short_tsym=cand.short_tsym,
            long_tsym=cand.long_tsym,
            short_strike=cand.short_strike,
            long_strike=cand.long_strike,
            expiry=cand.expiry.isoformat(),
            lot_size=cand.lot_size,
            tick_size=cand.tick_size,
            lots=chosen_lots,
            target_qty=chosen_lots * cand.lot_size,
            status="ENTERING_HEDGE",
            entry_spot=nifty_spot,
            last_spot=nifty_spot,
            last_short_ask=cand.short_ask,
            last_long_bid=cand.long_bid,
            est_margin_rs=est_margin,
            entry_vix=cur_vix,
            entry_ema20=ema20,
            entry_ema50=ema50,
        )
        self.state.bear_spreads[u_key] = spread
        res = self.spread_executor.enter_bear_spread(spread, long_ask=cand.long_ask, short_bid=cand.short_bid)
        if res.unresolved:
            self._notify(format_hb_stock_unresolved(self.config.mode, spread.unresolved_order_side or "ENTRY", spread.short_tsym, res.message))
            return None
        if res.success and spread.status == "OPEN":
            self._notify(
                format_hb_bear_spread_entry(
                    self.config.mode,
                    u_key,
                    spread.short_tsym,
                    spread.long_tsym,
                    spread.short_filled_qty,
                    spread.lots,
                    spread.entry_credit,
                    spread.short_entry_price,
                    spread.long_entry_price,
                    nifty_spot,
                    ema20,
                    ema50,
                    cur_vix,
                    cand.dte_trading,
                    spread.expiry,
                )
            )
            return {"underlying": u_key, "short_tsym": spread.short_tsym, "long_tsym": spread.long_tsym, "lots": spread.lots}
        if spread.status == "CLOSED":
            reason = spread.pending_exit_reason or "NON_POSITIVE_CREDIT"
            pnl = self._record_closed_bear_spread(spread, reason, now_ist)
            return {"underlying": u_key, "short_tsym": spread.short_tsym, "long_tsym": spread.long_tsym, "action": "EXITED", "reason": reason, "pnl": pnl}
        if spread.status == "ABORTED":
            if spread.long_exit_filled_qty > 0 or spread.short_exit_filled_qty > 0:
                self._record_closed_bear_spread(spread, spread.pending_exit_reason or "ABORTED", now_ist)
            else:
                self.state.bear_spreads.pop(u_key, None)
                self._save_state()
        return None

    def step(self) -> Dict[str, Any]:
        """Execute one synchronous monitoring, reconciliation, and EOD entry cycle."""
        now_ist = self._now_ist()
        today = now_ist.date()
        is_open, mkt_reason = is_market_open(now_ist.replace(tzinfo=None), ignore_holidays=self.config.ignore_holidays)
        if not is_open:
            logger.debug("[HB-STOCK-DESK] Skipping tick: %s", mkt_reason)
            return {"action": "MARKET_CLOSED", "reason": mkt_reason, "entered": [], "exited": [], "exit_events": [], "entry_events": []}

        exit_events: List[Dict[str, Any]] = []
        exit_events.extend(self._recover_interrupted_positions(now_ist))
        self._ensure_instruments(today)
        exit_events.extend(self._reconcile_live_positions(now_ist))

        if self.config.check_earnings:
            snap = self._get_universe(today)
            syms = [s.symbol for s in snap.stocks] if snap else []
            syms.extend(self.state.positions.keys())
            self._refresh_earnings_once(today, syms)

        exited = self._monitor_open_positions(now_ist)
        exited.extend(self._monitor_bear_spreads(now_ist))
        exit_events.extend(exited)

        entered: List[Dict[str, Any]] = []
        if self._is_in_entry_window(now_ist) and self.state.last_entry_scan_date != today.isoformat():
            entered = self._scan_and_enter(now_ist)
            self.state.last_entry_scan_date = today.isoformat()
            self._save_state()

        if any(e.get("action") == "ENTERED" for e in entered) or exit_events:
            action = "ACTIVE"
        else:
            action = "HOLD"
        return {
            "action": action,
            "entered": entered,
            "entry_events": entered,
            "exited": exited,
            "exit_events": exit_events,
            "open_positions": len(self.state.positions),
            "open_bear_spreads": len(self.state.bear_spreads),
        }

    def run_once(self) -> Dict[str, Any]:
        """Execute one step (alias of `step()`)."""
        return self.step()

    def run_forever(self, max_cycles: Optional[int] = None) -> None:
        """Continuous daemon loop catching non-auth exceptions and notifying Telegram."""
        cycles = 0
        while max_cycles is None or cycles < max_cycles:
            cycles += 1
            try:
                self.step()
            except Exception as exc:
                if is_token_error(exc):
                    logger.warning("[HB-STOCK-DESK] Token error escaped cycle; refreshing session: %s", exc)
                    try:
                        refreshed = self._session_refresher(self.kite)
                        self._apply_refreshed_kite(refreshed)
                    except Exception as ref_err:
                        self._notify(format_hb_stock_error(f"Session refresh failed: {ref_err}"))
                else:
                    logger.exception("[HB-STOCK-DESK] Cycle error: %s", exc)
                    self._notify(format_hb_stock_error(str(exc)))
            if max_cycles is not None and cycles >= max_cycles:
                break
            self.sleep_fn(float(self.config.poll_interval_sec))


# Backward-compat alias
HbPutSellerDesk = HbStockSellerDesk
