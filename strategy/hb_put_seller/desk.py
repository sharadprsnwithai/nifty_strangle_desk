"""Automated High-Beta Top 50 4%-OTM Monthly Put Selling Desk orchestrator."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np

from kite.client import is_token_error
from notifications.formatters import (
    format_hb_put_already_flat,
    format_hb_put_earnings_skip,
    format_hb_put_entry,
    format_hb_put_error,
    format_hb_put_exit,
    format_hb_put_partial,
    format_hb_put_reconciled,
    format_hb_put_regime_skip,
    format_hb_put_universe_refresh,
    format_hb_put_unresolved,
    format_state_fallback_warning,
)
from strategy.broker_utils import strip_exchange_prefix
from strategy.costs import calculate_trade_costs
from strategy.earnings_calendar import EarningsCalendarManager
from strategy.event_calendar import event_day_name
from strategy.hb_put_seller.executor import HbPutExecutor
from strategy.hb_put_seller.models import (
    HbPutDeskState,
    HbPutSellerConfig,
    ShortPutPosition,
    UniverseSnapshot,
)
from strategy.hb_put_seller.sectors import KNOWN_FNO_SECTORS
from strategy.hb_put_seller.signals import (
    INDIA_VIX_SYMBOL,
    INDIA_VIX_TOKEN,
    NIFTY_50_SYMBOL,
    DailySignalSnapshot,
    compute_daily_and_weekly_indicators,
    evaluate_nifty_ema50_gate,
    evaluate_vix_spike_gate,
    select_4otm_put_contract,
)
from strategy.hb_put_seller.universe import HighBetaUniverseManager
from strategy.holidays import is_market_open
from strategy.indicators import NIFTY_INDEX_TOKEN
from strategy.ledger import append_trade_ledger
from strategy.protocols import OrderExecutionPort, PositionBook, QuoteFeed, SessionRefresher
from strategy.state_store import JsonStateStore

logger = logging.getLogger("strategy.hb_put_seller.desk")
_IST = ZoneInfo("Asia/Kolkata")


def _parse_hhmm(raw: str) -> time:
    hh, mm = raw.strip().split(":", 1)
    return time(int(hh), int(mm))


def _now_ist_naive() -> datetime:
    return datetime.now(_IST).replace(tzinfo=None)


class HbQuoteFeed(QuoteFeed, Protocol):
    """Extended quote protocol requiring full depth quote() for liquidity validation."""

    def quote(self, instruments: Any) -> Dict[str, Any]: ...


class HbPutSellerDesk:
    """Manages High-Beta Top 50 4%-OTM Short Put positions in PAPER or LIVE mode."""

    def __init__(
        self,
        kite: HbQuoteFeed,
        order_manager: OrderExecutionPort,
        config: Optional[HbPutSellerConfig] = None,
        notifier: Optional[Any] = None,
        state_store: Optional[JsonStateStore] = None,
        universe_manager: Optional[HighBetaUniverseManager] = None,
        executor: Optional[HbPutExecutor] = None,
        earnings_manager: Optional[EarningsCalendarManager] = None,
        session_refresher: Optional[SessionRefresher] = None,
        now_fn: Callable[[], datetime] = _now_ist_naive,
        rate_limit_sec: float = 0.12,
    ) -> None:
        self.kite = kite
        self.order_manager = order_manager
        self.config = config or HbPutSellerConfig()
        self.notifier = notifier
        self.session_refresher = session_refresher
        self.now_fn = now_fn
        self.rate_limit_sec = max(0.0, float(rate_limit_sec))
        self.ledger_path = Path(self.config.ledger_file)
        self.state_store = state_store or JsonStateStore(
            self.config.state_file,
            on_fallback=self._handle_state_fallback,
        )
        self.universe_manager = universe_manager or HighBetaUniverseManager(
            kite=self.kite,
            config=self.config,
        )
        self.executor = executor or HbPutExecutor(
            order_manager=self.order_manager,
            state_store=self.state_store,
            product=self.config.product,
        )
        self.earnings_manager = earnings_manager or EarningsCalendarManager(
            cache_file=Path(self.config.earnings_file),
            now_fn=self.now_fn,
        )
        self.state = HbPutDeskState(mode=self.config.mode)
        self._nse_cache_date: Optional[date] = None
        self._nse_cache: List[Dict[str, Any]] = []
        self._nfo_cache_date: Optional[date] = None
        self._nfo_cache: List[Dict[str, Any]] = []
        self._empty_reconcile_count: int = 0
        self.load_state()

    def _log_prefix(self) -> str:
        return f"[HB-PUT-{self.config.mode}]"

    def _notify(self, html_msg: str) -> None:
        if self.notifier is None:
            return
        send_fn = getattr(self.notifier, "send_message", None)
        if callable(send_fn):
            try:
                send_fn(html_msg)
            except Exception as exc:
                logger.warning("%s Telegram notification failed: %s", self._log_prefix(), exc)

    def _handle_state_fallback(self, primary: Path, err: Exception, fallback: Path) -> None:
        logger.warning("%s Primary state save failed at %s (%s); fell back to %s.", self._log_prefix(), primary, err, fallback)
        self._notify(format_state_fallback_warning(primary, err, fallback))

    def load_state(self) -> None:
        raw = self.state_store.load()
        if raw:
            loaded = HbPutDeskState.from_dict(raw)
            if loaded.mode and loaded.mode != self.config.mode:
                logger.warning(
                    "%s Mode mismatch (state=%s vs desk=%s); resetting to empty state.",
                    self._log_prefix(),
                    loaded.mode,
                    self.config.mode,
                )
                self.state = HbPutDeskState(mode=self.config.mode)
                return
            self.state = loaded
            logger.info(
                "%s Loaded state: open_positions=%d, closed_trades=%d, last_scan=%s.",
                self._log_prefix(),
                len(self.state.positions),
                len(self.state.closed_trades),
                self.state.last_entry_scan_date or "-",
            )
        else:
            self.state = HbPutDeskState(mode=self.config.mode)

    def save_state(self) -> bool:
        self.state.mode = self.config.mode
        return self.state_store.save(self.state.to_dict())

    def _call_kite(self, op_desc: str, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except Exception as exc:
            if is_token_error(exc) and self.session_refresher is not None:
                logger.warning("%s Token error during %s; refreshing session...", self._log_prefix(), op_desc)
                refreshed = self.session_refresher(self.kite, force_login=False)
                if refreshed is not None:
                    self.kite = refreshed
                    if self.config.mode == "LIVE" and hasattr(self.order_manager, "kite"):
                        self.order_manager.kite = refreshed
                return fn()
            raise

    def _get_instruments(self, exchange: str, today: date) -> List[Dict[str, Any]]:
        if exchange == "NSE":
            if self._nse_cache_date == today and self._nse_cache:
                return self._nse_cache
            rows = list(self._call_kite("NSE instruments", lambda: self.kite.instruments("NSE")) or [])
            self._nse_cache = rows
            self._nse_cache_date = today
            return rows
        if self._nfo_cache_date == today and self._nfo_cache:
            return self._nfo_cache
        rows = list(self._call_kite("NFO instruments", lambda: self.kite.instruments("NFO")) or [])
        self._nfo_cache = rows
        self._nfo_cache_date = today
        return rows

    def _reconcile_live_positions(self) -> None:
        """Sync LIVE Kite net short positions with local desk state."""
        if self.config.mode != "LIVE" or not self.state.positions or not isinstance(self.kite, PositionBook):
            return
        pos_book = self._call_kite("positions", self.kite.positions)
        if not isinstance(pos_book, dict) or pos_book.get("net") is None:
            logger.warning("%s Reconciliation skipped: missing net positions list.", self._log_prefix())
            return

        net_rows = pos_book.get("net") or []
        if not net_rows:
            self._empty_reconcile_count += 1
            if self._empty_reconcile_count < 2:
                logger.warning("%s Empty net positions (%d/2); deferring state reset.", self._log_prefix(), self._empty_reconcile_count)
                return
            self._empty_reconcile_count = 0
            for sym in list(self.state.positions.keys()):
                pos = self.state.positions[sym]
                if pos.unresolved_order_id:
                    continue
                self.state.positions.pop(sym, None)
                self._notify(format_hb_put_reconciled(sym, pos.opt_tsym, "0 qty across 2 consecutive polls; cleared local state."))
            self.save_state()
            return

        self._empty_reconcile_count = 0
        live_qty: Dict[str, int] = {}
        for row in net_rows:
            if str(row.get("exchange", "")).upper() != "NFO":
                continue
            tsym = str(row.get("tradingsymbol", "")).upper()
            live_qty[tsym] = live_qty.get(tsym, 0) + int(row.get("quantity") or 0)

        changed = False
        for sym in list(self.state.positions.keys()):
            pos = self.state.positions[sym]
            if pos.unresolved_order_id or pos.status == "ENTERING":
                continue
            bare = strip_exchange_prefix(pos.opt_tsym).upper()
            broker_net = live_qty.get(bare, 0)
            if broker_net >= 0:
                self.state.positions.pop(sym, None)
                changed = True
                self._notify(format_hb_put_reconciled(sym, pos.opt_tsym, f"closed externally at broker (net={broker_net})."))
            elif abs(broker_net) != pos.filled_qty:
                old_q = pos.filled_qty
                pos.filled_qty = abs(broker_net)
                changed = True
                self._notify(format_hb_put_reconciled(sym, pos.opt_tsym, f"qty synced {old_q} -> {pos.filled_qty}."))
        if changed:
            self.save_state()

    def _record_closed_trade(self, pos: ShortPutPosition, reason: str, exit_dt: datetime) -> None:
        qty = max(pos.exit_filled_qty, pos.target_qty)
        costs_info = calculate_trade_costs(
            entry_price=max(0.0, pos.entry_price),
            exit_price=max(0.0, pos.exit_price),
            quantity=qty,
            slippage_per_share=0.0,
        )
        try:
            entry_d = datetime.fromisoformat(pos.entry_time).date() if pos.entry_time else exit_dt.date()
        except ValueError:
            entry_d = exit_dt.date()
        hold_days = max(0, (exit_dt.date() - entry_d).days)

        net_pnl_val = round(costs_info["gross_pnl"] - costs_info["statutory_taxes"], 2)
        costs_val = float(costs_info["statutory_taxes"])
        record: Dict[str, Any] = {
            "underlying": pos.underlying,
            "opt_tsym": pos.opt_tsym,
            "strike": pos.strike,
            "expiry": pos.expiry,
            "qty": qty,
            "entry_time": pos.entry_time,
            "exit_time": exit_dt.isoformat(timespec="seconds"),
            "entry_price": pos.entry_price,
            "exit_price": pos.exit_price,
            "gross_pnl": costs_info["gross_pnl"],
            "costs": costs_val,
            "net_pnl": net_pnl_val,
            "reason": reason,
            "hold_days": hold_days,
        }
        self.state.closed_trades.append(record)
        self.state.positions.pop(pos.underlying, None)
        self.save_state()

        append_trade_ledger(
            {
                "date": exit_dt.date().isoformat(),
                "desk": "HB_PUT_SELLER",
                "mode": self.config.mode,
                "direction": "BULL_SHORT_PE",
                "instrument": pos.opt_tsym,
                "lots": pos.lots,
                "quantity": qty,
                "entry_time": pos.entry_time,
                "exit_time": exit_dt.isoformat(timespec="seconds"),
                "entry_price": pos.entry_price,
                "exit_price": pos.exit_price,
                "why_taken": f"beta60={pos.beta60:.2f},wRSI={pos.weekly_rsi:.1f}",
                "exit_reason": reason,
                "realized_pnl": net_pnl_val,
            },
            self.ledger_path,
        )
        self._notify(
            format_hb_put_exit(
                mode=self.config.mode,
                underlying=pos.underlying,
                reason=reason,
                opt_tsym=pos.opt_tsym,
                qty=qty,
                entry_px=pos.entry_price,
                exit_px=pos.exit_price,
                net_pnl=net_pnl_val,
                costs=costs_val,
                hold_days=hold_days,
            )
        )

    def _fetch_ltp_map(self, instruments: Sequence[str]) -> Dict[str, float]:
        if not instruments:
            return {}
        raw = self._call_kite("ltp", lambda: self.kite.ltp(list(instruments))) or {}
        out: Dict[str, float] = {}
        for key, val in raw.items():
            if isinstance(val, dict) and val.get("last_price") is not None:
                out[str(key)] = float(val["last_price"])
        return out

    def _fetch_daily_bars(self, sym: str, token: int, start_str: str, to_str: str) -> List[Dict[str, Any]]:
        def _call() -> Any:
            return self.kite.historical_data(token, start_str, to_str, "day")

        return list(self._call_kite(f"daily {sym}", _call) or [])

    def _estimate_open_margin_rs(self) -> float:
        """Estimate total NRML short-put margin deployed across currently held positions."""
        total = 0.0
        for pos in self.state.positions.values():
            if pos.est_margin_rs > 0:
                total += pos.est_margin_rs
            else:
                qty = max(pos.filled_qty, pos.target_qty, pos.lot_size * max(pos.lots, 1))
                total += pos.entry_spot * qty * self.config.nrml_margin_pct
        return total

    def _check_entry_regime_gates(self, today: date) -> Optional[Dict[str, Any]]:
        """Evaluate optional NIFTY > 50 EMA and India VIX spike entry blocks."""
        need_nifty = bool(self.config.nifty_ema50_gate)
        need_vix = bool(self.config.vix_spike_block)
        if not (need_nifty or need_vix):
            return None

        ltp_syms: List[str] = []
        if need_nifty:
            ltp_syms.append(NIFTY_50_SYMBOL)
        if need_vix:
            ltp_syms.append(INDIA_VIX_SYMBOL)
        regime_ltp = self._fetch_ltp_map(ltp_syms)

        reasons: List[str] = []
        nifty_spot, nifty_ema50 = 0.0, 0.0
        cur_vix, vix_ma5 = 0.0, 0.0
        to_str = today.strftime("%Y-%m-%d")

        if need_nifty:
            nifty_rows = self._fetch_daily_bars(
                "NIFTY50", NIFTY_INDEX_TOKEN, (today - timedelta(days=150)).strftime("%Y-%m-%d"), to_str
            )
            nifty_ok, nifty_spot, nifty_ema50 = evaluate_nifty_ema50_gate(
                nifty_rows, today, live_nifty_spot=regime_ltp.get(NIFTY_50_SYMBOL)
            )
            if not nifty_ok:
                reasons.append(f"NIFTY {nifty_spot:,.1f} <= EMA50 {nifty_ema50:,.1f}")

        if need_vix:
            vix_rows = self._fetch_daily_bars(
                "INDIAVIX", INDIA_VIX_TOKEN, (today - timedelta(days=25)).strftime("%Y-%m-%d"), to_str
            )
            vix_ok, cur_vix, vix_ma5 = evaluate_vix_spike_gate(
                vix_rows,
                today,
                live_vix=regime_ltp.get(INDIA_VIX_SYMBOL),
                max_level=self.config.vix_max_level,
                spike_ratio=self.config.vix_spike_ratio,
            )
            if not vix_ok:
                reasons.append(
                    f"VIX {cur_vix:.2f} (limit {self.config.vix_max_level:.1f}, "
                    f"{self.config.vix_spike_ratio:.2f}x MA5 {vix_ma5:.2f})"
                )

        if not reasons:
            return None

        return {
            "action": "SKIPPED_REGIME",
            "reasons": reasons,
            "nifty_spot": nifty_spot,
            "nifty_ema50": nifty_ema50,
            "current_vix": cur_vix,
            "vix_ma5": vix_ma5,
        }

    def _fetch_quotes(self, symbols: Sequence[str]) -> Dict[str, Any]:
        def _call() -> Any:
            return self.kite.quote(list(symbols))

        return dict(self._call_kite("quote", _call) or {})

    def _monitor_open_positions(
        self,
        now_dt: datetime,
        universe: UniverseSnapshot,
    ) -> List[Dict[str, Any]]:
        """Monitor open positions for TP (60%), EMA20-Low SL, Pre-Expiry (DTE<=2), and unresolved orders."""
        events: List[Dict[str, Any]] = []
        if not self.state.positions:
            return events

        token_by_sym = {s.symbol: s.nse_token for s in universe.stocks}
        inst_keys: List[str] = []
        for sym in self.state.positions:
            pos_item = self.state.positions[sym]
            inst_keys.append(pos_item.opt_tsym)
            inst_keys.append(f"NSE:{sym}")
        ltp_map = self._fetch_ltp_map(inst_keys)

        today = now_dt.date()
        if self.config.check_earnings:
            self.earnings_manager.refresh_for_symbols(list(self.state.positions.keys()), today)
        is_eod_window = now_dt.time() >= _parse_hhmm(self.config.entry_time_ist)
        start_str = (today - timedelta(days=340)).strftime("%Y-%m-%d")
        to_str = today.strftime("%Y-%m-%d")

        for sym in list(self.state.positions.keys()):
            pos_opt = self.state.positions.get(sym)
            if pos_opt is None:
                continue
            pos: ShortPutPosition = pos_opt

            if pos.unresolved_order_id:
                ok, msg = self.executor.reconcile_unresolved(pos, self.state)
                if not ok:
                    events.append({"symbol": sym, "action": "UNRESOLVED", "detail": msg})
                    continue
                if pos.status == "ABORTED":
                    self.state.positions.pop(sym, None)
                    self.save_state()
                    events.append({"symbol": sym, "action": "ENTRY_ABORTED_RECONCILED"})
                    continue
                if pos.status == "CLOSED" or pos.filled_qty <= 0:
                    self._record_closed_trade(pos, pos.pending_exit_reason or "RECONCILED", now_dt)
                    events.append({"symbol": sym, "action": "CLOSED_RECONCILED"})
                    continue

            opt_ltp = ltp_map.get(pos.opt_tsym, 0.0)
            spot_ltp = ltp_map.get(f"NSE:{sym}", pos.last_spot)
            if opt_ltp > 0:
                pos.last_opt_ltp = opt_ltp
            if spot_ltp > 0:
                pos.last_spot = spot_ltp
            pos.last_checked_at = now_dt.isoformat(timespec="seconds")

            # 1. Check TP target and Trailing Profit Lock (e.g., arm >=40% credit, exit <=15%)
            tp_target_px = pos.entry_price * (1.0 - self.config.tp_credit_pct)
            tp_label = f"TP_{int(round(self.config.tp_credit_pct * 100))}PCT"
            exit_reason: Optional[str] = None
            if opt_ltp > 0 and pos.entry_price > 0:
                cur_prof_pct = (pos.entry_price - opt_ltp) / pos.entry_price
                if cur_prof_pct > pos.max_profit_pct:
                    pos.max_profit_pct = round(cur_prof_pct, 4)
                if opt_ltp <= tp_target_px:
                    exit_reason = tp_label
                elif (
                    self.config.trail_lock_trigger_pct > 0
                    and pos.max_profit_pct >= self.config.trail_lock_trigger_pct
                    and cur_prof_pct <= self.config.trail_lock_floor_pct
                ):
                    exit_reason = "TRAIL_LOCK"
            elif opt_ltp > 0 and opt_ltp <= tp_target_px:
                exit_reason = tp_label

            # 2. Check DTE <= exit_dte
            if exit_reason is None:
                try:
                    exp_d = date.fromisoformat(pos.expiry[:10])
                    dte_rem = int(np.busday_count(today, exp_d))
                    if dte_rem <= self.config.exit_dte:
                        exit_reason = "PRE_EXPIRY"
                except ValueError:
                    pass

            # 2b. Exit held short puts cleanly before scheduled financial results
            if exit_reason is None and self.config.check_earnings:
                exit_hit, earn_ev = self.earnings_manager.should_exit_position(
                    sym, today, exit_days=self.config.earnings_exit_days
                )
                if exit_hit and earn_ev is not None:
                    logger.info(
                        "%s Pre-results exit triggered for %s (results on %s via %s)",
                        self._log_prefix(),
                        sym,
                        earn_ev.result_date.isoformat(),
                        earn_ev.source,
                    )
                    exit_reason = "EARNINGS_EXIT"

            # 3. Check spot Close < EMA20_low (using prior completed close intraday, or live spot at >= 15:20 IST)
            if exit_reason is None:
                tok = token_by_sym.get(sym)
                if tok:
                    rows = self._fetch_daily_bars(sym, tok, start_str, to_str)
                    eval_spot = spot_ltp if (is_eod_window and spot_ltp > 0) else None
                    sig = compute_daily_and_weekly_indicators(rows, self.config, today, live_spot=eval_spot)
                    if sig is not None:
                        pos.ema20_low = sig.ema20_low
                        pos.ema20_high = sig.ema20_high
                        pos.ema200 = sig.ema200
                        pos.weekly_rsi = sig.weekly_rsi
                        if sig.exit_signal:
                            exit_reason = "EMA20_LOW_SL"

            if exit_reason is None:
                continue

            buyback_px = opt_ltp if opt_ltp > 0 else max(pos.tick_size, pos.last_opt_ltp or pos.entry_price)
            res = self.executor.exit_short_put(pos, self.state, buyback_px, exit_reason, self.kite)
            if res.status == "ALREADY_FLAT":
                est_pnl = (pos.entry_price - buyback_px) * max(pos.target_qty, 1)
                self.state.positions.pop(sym, None)
                self.save_state()
                self._notify(format_hb_put_already_flat(sym, pos.opt_tsym, exit_reason, est_pnl))
                events.append({"symbol": sym, "action": "ALREADY_FLAT", "reason": exit_reason})
            elif res.status == "UNRESOLVED":
                self._notify(format_hb_put_unresolved(self.config.mode, "EXIT", pos.opt_tsym, res.error))
                events.append({"symbol": sym, "action": "EXIT_UNRESOLVED", "reason": exit_reason})
            elif res.ok:
                self._record_closed_trade(pos, exit_reason, now_dt)
                events.append({"symbol": sym, "action": "EXITED", "reason": exit_reason})
            else:
                if res.filled_qty > 0:
                    self._notify(format_hb_put_partial(self.config.mode, "EXIT", pos.opt_tsym, pos.exit_filled_qty, pos.target_qty))
                events.append({"symbol": sym, "action": "EXIT_FAILED", "detail": res.error})

        self.save_state()
        return events

    def _scan_and_enter(
        self,
        now_dt: datetime,
        universe: UniverseSnapshot,
        dry_run: bool = False,
        force_scan: bool = False,
    ) -> List[Dict[str, Any]]:
        today = now_dt.date()
        today_str = today.isoformat()
        if not force_scan:
            if self.state.last_entry_scan_date == today_str:
                return []
            start_t = _parse_hhmm(self.config.entry_time_ist)
            end_t = _parse_hhmm(self.config.entry_cutoff_ist)
            if not (start_t <= now_dt.time() <= end_t):
                return []

        if self.config.skip_event_days:
            ev = event_day_name(today)
            if ev:
                logger.info("%s Skipping entry scan on event day: %s", self._log_prefix(), ev)
                self.state.last_entry_scan_date = today_str
                self.save_state()
                return [{"action": "SKIPPED_EVENT", "event": ev}]

        slots_open = self.config.max_positions - len(self.state.positions)
        if slots_open <= 0:
            self.state.last_entry_scan_date = today_str
            self.save_state()
            return [{"action": "MAX_POSITIONS_FULL"}]

        regime_skip = self._check_entry_regime_gates(today)
        if regime_skip is not None:
            logger.info("%s Entry scan skipped by regime gate: %s", self._log_prefix(), "; ".join(regime_skip["reasons"]))
            self._notify(
                format_hb_put_regime_skip(
                    mode=self.config.mode,
                    reasons=regime_skip["reasons"],
                    nifty_spot=float(regime_skip["nifty_spot"]),
                    nifty_ema50=float(regime_skip["nifty_ema50"]),
                    current_vix=float(regime_skip["current_vix"]),
                    vix_ma5=float(regime_skip["vix_ma5"]),
                )
            )
            if not dry_run:
                self.state.last_entry_scan_date = today_str
                self.save_state()
            return [regime_skip]

        excluded = set(self.config.excluded_symbols)
        closed_today = {
            str(t.get("underlying", "")).upper()
            for t in self.state.closed_trades
            if str(t.get("exit_time", "")).startswith(today_str)
        }
        candidates_stocks = [
            s for s in universe.stocks
            if s.symbol not in self.state.positions
            and s.symbol not in excluded
            and s.symbol not in closed_today
        ]
        if self.config.check_earnings and candidates_stocks:
            self.earnings_manager.refresh_for_symbols([s.symbol for s in candidates_stocks], today)
            filtered_stocks = []
            skipped_earnings: List[Tuple[str, str]] = []
            for s in candidates_stocks:
                avoid, earn_ev = self.earnings_manager.should_avoid_entry(
                    s.symbol, today, avoid_days=self.config.earnings_avoid_days
                )
                if avoid and earn_ev is not None:
                    logger.info(
                        "%s Skipping %s entry: results scheduled %s (%s)",
                        self._log_prefix(),
                        s.symbol,
                        earn_ev.result_date.isoformat(),
                        earn_ev.source,
                    )
                    skipped_earnings.append((s.symbol, earn_ev.result_date.isoformat()))
                else:
                    filtered_stocks.append(s)
            candidates_stocks = filtered_stocks
            if skipped_earnings:
                self._notify(format_hb_put_earnings_skip(self.config.mode, skipped_earnings))

        if not candidates_stocks:
            self.state.last_entry_scan_date = today_str
            self.save_state()
            return []

        ltp_map = self._fetch_ltp_map([f"NSE:{s.symbol}" for s in candidates_stocks])
        start_str = (today - timedelta(days=340)).strftime("%Y-%m-%d")
        to_str = today.strftime("%Y-%m-%d")

        signals: List[Tuple[DailySignalSnapshot, Any]] = []
        for u_stock in candidates_stocks:
            rows = self._fetch_daily_bars(u_stock.symbol, u_stock.nse_token, start_str, to_str)
            live_spot = ltp_map.get(f"NSE:{u_stock.symbol}") or u_stock.last_close
            snap = compute_daily_and_weekly_indicators(rows, self.config, today, live_spot=live_spot)
            if snap is not None and snap.entry_signal and not snap.exit_signal:
                signals.append(
                    (
                        DailySignalSnapshot(
                            symbol=u_stock.symbol,
                            spot=snap.spot,
                            ema20_high=snap.ema20_high,
                            ema20_low=snap.ema20_low,
                            ema200=snap.ema200,
                            weekly_rsi=snap.weekly_rsi,
                            entry_signal=snap.entry_signal,
                            exit_signal=snap.exit_signal,
                            rank_score=snap.rank_score,
                        ),
                        u_stock,
                    )
                )

        signals.sort(key=lambda pair: pair[0].rank_score, reverse=True)
        nfo_insts = self._get_instruments("NFO", today) if signals else []
        open_margin_rs = self._estimate_open_margin_rs()
        sector_by_sym = {
            s.symbol: (s.sector or KNOWN_FNO_SECTORS.get(s.symbol, "OTHER"))
            for s in universe.stocks
        }
        sector_counts: Dict[str, int] = {}
        for open_pos in self.state.positions.values():
            if open_pos.status in ("CLOSED", "ABORTED"):
                continue
            pos_sec = open_pos.sector or sector_by_sym.get(open_pos.underlying) or KNOWN_FNO_SECTORS.get(open_pos.underlying, "OTHER")
            sector_counts[pos_sec] = sector_counts.get(pos_sec, 0) + 1
        entry_events: List[Dict[str, Any]] = []

        for sig, u_stock in signals:
            if len(self.state.positions) >= self.config.max_positions:
                break
            sec = u_stock.sector or sector_by_sym.get(sig.symbol) or KNOWN_FNO_SECTORS.get(sig.symbol, "OTHER")
            if self.config.max_per_sector > 0 and sector_counts.get(sec, 0) >= self.config.max_per_sector:
                logger.info(
                    "%s Skipped %s: sector %s at cap (%d/%d)",
                    self._log_prefix(),
                    sig.symbol,
                    sec,
                    sector_counts[sec],
                    self.config.max_per_sector,
                )
                continue
            opt_cand, rej = select_4otm_put_contract(
                nfo_instruments=nfo_insts,
                underlying=sig.symbol,
                spot=sig.spot,
                today_date=today,
                cfg=self.config,
                quote_lookup=self._fetch_quotes,
            )
            if opt_cand is None:
                logger.info("%s Rejected %s: %s", self._log_prefix(), sig.symbol, rej)
                continue

            target_qty = opt_cand.lot_size * self.config.lots_per_stock
            cand_margin_rs = sig.spot * target_qty * self.config.nrml_margin_pct
            if (
                self.config.max_total_margin_rs > 0
                and (open_margin_rs + cand_margin_rs) > self.config.max_total_margin_rs
            ):
                logger.info(
                    "%s Skipped %s: NRML margin Rs %.1fL + Rs %.1fL > cap Rs %.1fL",
                    self._log_prefix(),
                    sig.symbol,
                    open_margin_rs / 100_000.0,
                    cand_margin_rs / 100_000.0,
                    self.config.max_total_margin_rs / 100_000.0,
                )
                continue

            if dry_run:
                entry_events.append({
                    "action": "DRY_RUN_CANDIDATE",
                    "symbol": sig.symbol,
                    "sector": sec,
                    "opt_tsym": opt_cand.opt_tsym,
                    "bid": opt_cand.bid,
                    "dte": opt_cand.dte_trading,
                    "beta60": u_stock.beta60,
                    "weekly_rsi": sig.weekly_rsi,
                    "est_margin_rs": round(cand_margin_rs, 2),
                })
                open_margin_rs += cand_margin_rs
                sector_counts[sec] = sector_counts.get(sec, 0) + 1
                continue

            pos = ShortPutPosition(
                underlying=sig.symbol,
                opt_tsym=opt_cand.opt_tsym,
                strike=opt_cand.strike,
                expiry=opt_cand.expiry.isoformat(),
                lot_size=opt_cand.lot_size,
                tick_size=opt_cand.tick_size,
                lots=self.config.lots_per_stock,
                target_qty=target_qty,
                entry_spot=sig.spot,
                last_spot=sig.spot,
                last_opt_ltp=opt_cand.bid,
                est_margin_rs=round(cand_margin_rs, 2),
                entry_time=now_dt.isoformat(timespec="seconds"),
                beta60=u_stock.beta60,
                ema20_high=sig.ema20_high,
                ema20_low=sig.ema20_low,
                ema200=sig.ema200,
                weekly_rsi=sig.weekly_rsi,
                sector=sec,
            )
            res = self.executor.enter_short_put(pos, self.state, opt_cand.bid)
            if res.status == "UNRESOLVED":
                open_margin_rs += cand_margin_rs
                sector_counts[sec] = sector_counts.get(sec, 0) + 1
                self._notify(format_hb_put_unresolved(self.config.mode, "ENTRY", pos.opt_tsym, res.error))
                entry_events.append({"action": "ENTRY_UNRESOLVED", "symbol": sig.symbol})
            elif res.ok:
                open_margin_rs += cand_margin_rs
                sector_counts[sec] = sector_counts.get(sec, 0) + 1
                if res.status == "PARTIAL":
                    self._notify(format_hb_put_partial(self.config.mode, "ENTRY", pos.opt_tsym, res.filled_qty, pos.target_qty))
                self._notify(
                    format_hb_put_entry(
                        mode=self.config.mode,
                        underlying=sig.symbol,
                        opt_tsym=pos.opt_tsym,
                        qty=pos.filled_qty,
                        lots=pos.lots,
                        fill_px=pos.entry_price,
                        spot=sig.spot,
                        ema20_low=sig.ema20_low,
                        ema200=sig.ema200,
                        weekly_rsi=sig.weekly_rsi,
                        beta60=u_stock.beta60,
                        dte_trading=opt_cand.dte_trading,
                        expiry=pos.expiry,
                    )
                )
                entry_events.append({"action": "ENTERED", "symbol": sig.symbol, "opt_tsym": pos.opt_tsym, "fill_px": pos.entry_price})
            else:
                entry_events.append({"action": "ENTRY_FAILED", "symbol": sig.symbol, "detail": res.error})

        if not dry_run:
            self.state.last_entry_scan_date = today_str
            self.save_state()
        return entry_events

    def refresh_universe(self, force: bool = True) -> UniverseSnapshot:
        now_dt = self.now_fn()
        today = now_dt.date()
        nse = self._get_instruments("NSE", today)
        nfo = self._get_instruments("NFO", today)
        snap = self.universe_manager.get_or_refresh(today, nse_instruments=nse, nfo_instruments=nfo, force_refresh=force)
        if force and snap.stocks:
            top_txt = ", ".join(f"{s.symbol}({s.beta60:.2f})" for s in snap.stocks[:5])
            self._notify(format_hb_put_universe_refresh(len(snap.stocks), f"Top 5: {top_txt}"))
        return snap

    def step(self, dry_run: bool = False, force_scan: bool = False) -> Dict[str, Any]:
        """Execute one polling cycle: market check -> reconcile -> monitor exits -> daily entry scan."""
        now_dt = self.now_fn()
        if not self.config.ignore_holidays:
            open_ok, reason = is_market_open(now_dt)
            if not open_ok:
                return {"action": "SESSION_CLOSED", "reason": reason}

        try:
            self._reconcile_live_positions()
            today = now_dt.date()
            cached = self.universe_manager.load_cached()
            if self.universe_manager.is_stale(cached, today):
                universe = self.refresh_universe(force=True)
            else:
                assert cached is not None
                universe = cached

            exit_events = self._monitor_open_positions(now_dt, universe)
            entry_events = self._scan_and_enter(now_dt, universe, dry_run=dry_run, force_scan=force_scan)
            action = "ACTIVE" if (exit_events or entry_events) else ("HOLD" if self.state.positions else "IDLE")
            return {
                "action": action,
                "open_positions": len(self.state.positions),
                "exit_events": exit_events,
                "entry_events": entry_events,
            }
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.exception("%s Error during desk step: %s", self._log_prefix(), exc)
            self._notify(format_hb_put_error(str(exc)))
            return {"action": "ERROR", "detail": str(exc)}
