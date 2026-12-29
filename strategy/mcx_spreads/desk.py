"""GOLDM Final-10-DTE NRML Positional Credit Spread Desk orchestrator."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple
from zoneinfo import ZoneInfo

from kiteconnect.exceptions import KiteException
import requests

from notifications.formatters import (
    format_mcx_spread_entry,
    format_mcx_spread_error,
    format_mcx_spread_exit,
    format_state_fallback_warning,
)
from strategy.broker_utils import strip_exchange_prefix
from strategy.holidays import is_mcx_trading_holiday
from strategy.ledger import append_trade_ledger
from strategy.mcx_spreads.executor import McxSpreadExecutor
from strategy.mcx_spreads.models import McxSpreadConfig, SpreadPositionState
from strategy.mcx_spreads.signals import (
    McxContractPair,
    SpreadCandidate,
    _coerce_date,
    compute_ema20_signal,
    extract_bid_ask_oi,
    find_option_tradingsymbol,
    is_mcx_session_open,
    resolve_goldm_contracts,
    solve_credit_spread_strikes,
    validate_spread_liquidity,
)
from strategy.mcx_spreads.specs import compute_mcx_spread_leg_charges, get_mcx_spread_spec
from strategy.protocols import OrderExecutionPort, PositionBook, QuoteFeed, SessionRefresher
from strategy.state_store import JsonStateStore

logger = logging.getLogger("strategy.mcx_spreads.desk")
_IST = ZoneInfo("Asia/Kolkata")


def _next_mcx_trading_day(day: date) -> date:
    """Return the next MCX trading weekday, skipping weekends and MCX holidays."""
    cand = day + timedelta(days=1)
    for _ in range(10):
        is_hol, _ = is_mcx_trading_holiday(cand)
        if cand.weekday() < 5 and not is_hol:
            return cand
        cand += timedelta(days=1)
    return cand


class McxQuoteFeed(QuoteFeed, Protocol):
    """Extended quote protocol requiring full depth quote() for MCX spread liquidity checks."""

    def quote(self, instruments: Any) -> Dict[str, Any]: ...


class McxGoldmSpreadDesk:
    """Manages GOLDM 4-10 DTE credit spreads in PAPER or LIVE mode with atomic JSON state."""

    def __init__(
        self,
        kite: McxQuoteFeed,
        order_manager: OrderExecutionPort,
        config: Optional[McxSpreadConfig] = None,
        notifier: Optional[Any] = None,
        state_store: Optional[JsonStateStore] = None,
        session_refresher: Optional[SessionRefresher] = None,
        ledger_path: Optional[Path] = None,
        executor: Optional[McxSpreadExecutor] = None,
    ) -> None:
        self.kite = kite
        self.order_manager = order_manager
        self.config = config or McxSpreadConfig()
        self.spec = get_mcx_spread_spec(self.config.symbol)
        self.notifier = notifier
        self.session_refresher = session_refresher
        self.ledger_path = ledger_path or Path("data/mcx_goldm_spread_ledger.csv")
        self.state_store = state_store or JsonStateStore(
            self.config.state_file,
            on_fallback=self._handle_state_fallback,
        )
        self.executor = executor or McxSpreadExecutor(
            order_manager=self.order_manager,
            spec=self.spec,
            state_store=self.state_store,
            product=self.config.product,
        )
        self.state = SpreadPositionState(symbol=self.spec.name, contract_multiplier=self.spec.contract_multiplier)
        self._instruments_cache_date: Optional[date] = None
        self._instruments_cache: List[Dict[str, Any]] = []
        self._last_skip_log_key: Optional[Tuple[date, str, str]] = None
        self._empty_reconcile_count: int = 0
        self._last_entry_fail_at: Optional[datetime] = None
        self.load_state()

    def _log_prefix(self) -> str:
        return f"[{self.config.mode} | {self.spec.name}]"

    def _log_skip_gate(self, day: date, action: str, detail: str, level: int = logging.INFO) -> None:
        key = (day, action, detail)
        if getattr(self, "_last_skip_log_key", None) != key:
            logger.log(level, "%s %s: %s", self._log_prefix(), action, detail)
            self._last_skip_log_key = key
        else:
            logger.debug("%s %s: %s", self._log_prefix(), action, detail)

    def _handle_state_fallback(self, primary: Path, err: Exception, fallback: Path) -> None:
        logger.warning(
            "%s Primary state save failed at %s (%s); fell back to %s.",
            self._log_prefix(),
            primary,
            err,
            fallback,
        )
        self._notify(format_state_fallback_warning(primary, err, fallback))

    def _notify(self, html_msg: str) -> None:
        if self.notifier is None:
            return
        send_fn = getattr(self.notifier, "send_message", None)
        if callable(send_fn):
            try:
                send_fn(html_msg)
            except Exception as exc:
                logger.warning("%s Telegram notification failed: %s", self._log_prefix(), exc)

    def load_state(self) -> None:
        raw = self.state_store.load()
        if raw:
            loaded = SpreadPositionState.from_dict(raw)
            if loaded.mode and loaded.mode != self.config.mode:
                logger.warning(
                    "%s State mode mismatch (state=%s vs desk=%s) in %s; resetting to fresh IDLE state.",
                    self._log_prefix(),
                    loaded.mode,
                    self.config.mode,
                    self.state_store.state_file,
                )
                self.state = SpreadPositionState(
                    symbol=self.spec.name,
                    contract_multiplier=self.spec.contract_multiplier,
                    mode=self.config.mode,
                )
                return
            self.state = loaded
            if self.state.status != "IDLE":
                logger.info(
                    "%s Loaded non-IDLE persisted state from %s: status=%s, short=%s (%d), long=%s (%d), expiry=%s, unresolved=%s.",
                    self._log_prefix(),
                    self.state_store.state_file,
                    self.state.status,
                    self.state.short_tsym,
                    self.state.short_filled_qty,
                    self.state.long_tsym,
                    self.state.long_filled_qty,
                    self.state.opt_expiry,
                    self.state.unresolved_order_id or "-",
                )
            else:
                logger.info(
                    "%s Loaded IDLE state from %s (blocked_expiry=%s, closed_trades=%d).",
                    self._log_prefix(),
                    self.state_store.state_file,
                    self.state.blocked_expiry or "-",
                    len(self.state.closed_trades),
                )
        else:
            logger.info("%s Initialized fresh IDLE state (%s).", self._log_prefix(), self.state_store.state_file)

    def save_state(self) -> bool:
        return self.state_store.save(self.state.to_dict())

    def _call_kite(self, op_desc: str, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except Exception as exc:
            from kite.client import is_token_error

            if is_token_error(exc) and self.session_refresher is not None:
                logger.warning("%s Token error during %s; refreshing Kite session...", self._log_prefix(), op_desc)
                refreshed = self.session_refresher(self.kite, force_login=False)
                if refreshed is not None:
                    self.kite = refreshed
                    if self.config.mode == "LIVE" and hasattr(self.order_manager, "kite"):
                        self.order_manager.kite = refreshed
                return fn()
            raise

    def _get_mcx_instruments(self, today: date) -> List[Dict[str, Any]]:
        if self._instruments_cache_date == today and self._instruments_cache:
            return self._instruments_cache
        rows = self._call_kite("MCX instruments", lambda: self.kite.instruments("MCX"))
        self._instruments_cache = list(rows or [])
        self._instruments_cache_date = today
        return self._instruments_cache

    def _reconcile_live_positions(self) -> bool:
        """Verify live Kite MCX net positions match local OPEN state; return True if still open."""
        if self.config.mode != "LIVE" or not isinstance(self.kite, PositionBook):
            return True
        pos_book = self._call_kite("positions", self.kite.positions)
        if not isinstance(pos_book, dict) or "net" not in pos_book or pos_book.get("net") is None:
            logger.warning("%s Reconciliation: missing broker net positions list; skipping closed-leg inference.", self._log_prefix())
            return True

        net_rows = pos_book.get("net") or []
        short_bare = strip_exchange_prefix(self.state.short_tsym).upper()
        long_bare = strip_exchange_prefix(self.state.long_tsym).upper()
        if not net_rows:
            empty_cnt = getattr(self, "_empty_reconcile_count", 0) + 1
            self._empty_reconcile_count = empty_cnt
            if empty_cnt < 2:
                logger.warning(
                    "%s Reconciliation: Kite returned an empty net-position list (%d/2); skipping closed-leg inference this cycle.",
                    self._log_prefix(),
                    empty_cnt,
                )
                return True
            logger.warning(
                "%s Reconciliation: Kite returned empty net positions across %d consecutive polls for %s / %s; resetting local state.",
                self._log_prefix(),
                empty_cnt,
                short_bare,
                long_bare,
            )
            self._empty_reconcile_count = 0
            self.state.reset_active_leg()
            self.save_state()
            self._notify(
                format_mcx_spread_error(
                    f"Reconciliation reset {short_bare}/{long_bare}: Kite returned empty net positions across {empty_cnt} consecutive polls."
                )
            )
            return False

        self._empty_reconcile_count = 0
        prod_filter = self.config.product.upper().strip()
        exch_filter = self.spec.exchange.upper().strip()
        live_qty: Dict[str, int] = {}
        for row in net_rows:
            if str(row.get("exchange", "")).upper() != exch_filter:
                continue
            row_prod = str(row.get("product") or "").upper().strip()
            if prod_filter and row_prod and row_prod != prod_filter:
                continue
            tsym = str(row.get("tradingsymbol", "")).upper()
            live_qty[tsym] = live_qty.get(tsym, 0) + int(row.get("quantity", 0) or 0)

        raw_short = live_qty.get(short_bare, 0)
        raw_long = live_qty.get(long_bare, 0)
        if raw_short > 0 or raw_long < 0:
            logger.warning(
                "%s LIVE position sign mismatch on %s/%s: raw broker=(%d,%d) vs expected (short<=0, long>=0); preserving state.",
                self._log_prefix(),
                short_bare,
                long_bare,
                raw_short,
                raw_long,
            )
            return True

        short_live = max(0, -raw_short)
        long_live = max(0, raw_long)
        if short_live == 0 and long_live == 0:
            logger.warning("%s LIVE positions flat at broker for %s / %s; resetting local state.", self._log_prefix(), short_bare, long_bare)
            self.state.reset_active_leg()
            self.save_state()
            self._notify(
                format_mcx_spread_error(
                    f"LIVE positions flat at broker for {short_bare}/{long_bare}; local state reset to IDLE."
                )
            )
            return False

        if short_live > 0 and long_live == 0:
            logger.critical(
                "%s CRITICAL: Short leg %s (%d lots) is UNHEDGED at broker (long %s missing)!",
                self._log_prefix(),
                short_bare,
                short_live,
                long_bare,
            )
            self._notify(
                format_mcx_spread_error(
                    f"CRITICAL: Short leg {short_bare} ({short_live} lots) is UNHEDGED (long {long_bare} missing at broker)!"
                )
            )

        if short_live != self.state.short_filled_qty or long_live != self.state.long_filled_qty:
            logger.warning(
                "%s LIVE position sync %s/%s: local=(%d,%d) -> broker=(%d,%d)",
                self._log_prefix(),
                short_bare,
                long_bare,
                self.state.short_filled_qty,
                self.state.long_filled_qty,
                short_live,
                long_live,
            )
            self.state.short_filled_qty = short_live
            self.state.long_filled_qty = long_live
            self.save_state()
        return True

    def _calculate_spread_pnl(
        self,
        entry_short: float,
        entry_long: float,
        exit_short: float,
        exit_long: float,
        lots: int,
    ) -> Tuple[float, float, float]:
        mult = self.spec.contract_multiplier
        gross = round(((entry_short - exit_short) + (exit_long - entry_long)) * mult * lots, 2)
        fees = sum(
            compute_mcx_spread_leg_charges(side, px, mult, lots)["total"]
            for side, px in (
                ("BUY", entry_long),
                ("SELL", entry_short),
                ("BUY", exit_short),
                ("SELL", exit_long),
            )
        )
        costs = round(fees, 2)
        return gross, costs, round(gross - costs, 2)

    def _record_closed_trade(
        self,
        now_ist: datetime,
        reason: str,
        short_tsym: str,
        long_tsym: str,
        direction: str,
        opt_type: str,
        lots: int,
        entry_credit: float,
        exit_spread: float,
        gross_pnl: float,
        costs: float,
        net_pnl: float,
        entry_time: str,
    ) -> None:
        trade_rec = {
            "date": now_ist.date().isoformat(),
            "symbol": self.spec.name,
            "mode": self.config.mode,
            "direction": direction,
            "opt_type": opt_type,
            "short_tsym": short_tsym,
            "long_tsym": long_tsym,
            "lots": lots,
            "entry_credit": entry_credit,
            "exit_spread": round(exit_spread, 2),
            "gross_pnl": gross_pnl,
            "total_costs": costs,
            "net_pnl": net_pnl,
            "exit_reason": reason,
            "entry_time": entry_time,
            "exit_time": now_ist.isoformat(),
        }
        self.state.closed_trades.append(trade_rec)
        self.save_state()
        append_trade_ledger(
            {
                "date": now_ist.date().isoformat(),
                "desk": f"MCX_{self.spec.name}_SPREAD",
                "mode": self.config.mode,
                "direction": direction,
                "instrument": f"{short_tsym}/{long_tsym}",
                "lots": lots,
                "quantity": lots * self.spec.contract_multiplier,
                "entry_time": entry_time,
                "exit_time": now_ist.isoformat(),
                "entry_price": entry_credit,
                "exit_price": round(exit_spread, 2),
                "why_taken": f"EMA20_{direction}",
                "exit_reason": reason,
                "realized_pnl": net_pnl,
            },
            ledger_path=self.ledger_path,
        )

    def _manage_active_position(self, now_ist: datetime) -> Dict[str, Any]:
        # Reconcile unresolved order or partial exit before evaluating normal exits
        prev_status = self.state.status
        resolved, err = self._call_kite(
            "reconcile unresolved",
            lambda: self.executor._reconcile_unresolved_order(self.state),
        )
        if not resolved:
            logger.debug("%s Waiting on unresolved order: %s", self._log_prefix(), err)
            return {"action": "WAITING_ORDER", "error": err}

        if prev_status == "ENTERING_SHORT" and self.state.status == "OPEN" and not self.state.extra.get("entry_alert_sent"):
            self.state.extra["entry_alert_sent"] = True
            self.save_state()
            dte_hint = int(self.state.extra.get("pending_dte_cal") or 0)
            ema_hint = float(self.state.extra.get("pending_ema20") or 0.0)
            logger.info(
                "%s Spread ENTERED (%s): %s / %s | lots=%d | credit=%.2f | dte=%d.",
                self._log_prefix(),
                self.state.direction,
                self.state.short_tsym,
                self.state.long_tsym,
                self.state.lots,
                self.state.entry_credit,
                dte_hint,
            )
            self._notify(
                format_mcx_spread_entry(
                    self.config.mode,
                    self.spec.name,
                    self.state.direction,
                    self.state.short_tsym,
                    self.state.long_tsym,
                    self.state.lots,
                    self.state.entry_credit,
                    self.state.last_spot,
                    ema_hint,
                    dte_hint,
                )
            )

        if (
            self.state.status in ("EXITING_SHORT", "EXITING_LONG")
            and self.state.short_filled_qty == 0
            and self.state.long_filled_qty == 0
            and (self.state.short_exit_filled_qty > 0 or self.state.long_exit_filled_qty > 0)
        ):
            return self._execute_exit(
                now_ist,
                float(self.state.extra.get("last_exit_short_ref") or self.state.short_exit_price or 0.0),
                float(self.state.extra.get("last_exit_long_ref") or self.state.long_exit_price or 0.0),
                self.state.pending_exit_reason or "EXIT_RETRY",
            )

        if not self._reconcile_live_positions():
            return {"action": "RECONCILED_FLAT"}

        if self.state.status in ("EXITING_SHORT", "EXITING_LONG", "ENTERING_HEDGE", "ENTERING_SHORT"):
            quotes = self._call_kite("exit quotes", lambda: self.kite.quote([self.state.short_tsym, self.state.long_tsym])) or {}
            sq = quotes.get(self.state.short_tsym) or {}
            lq = quotes.get(self.state.long_tsym) or {}
            _, s_ask, _ = extract_bid_ask_oi(sq)
            l_bid, _, _ = extract_bid_ask_oi(lq)
            reason = self.state.pending_exit_reason or (
                "CRASH_RECOVERY" if self.state.status.startswith("ENTERING") else "EXIT_RETRY"
            )
            short_px = s_ask or float(sq.get("last_price") or 0.0) or self.state.short_entry_price
            long_px = l_bid or max(self.spec.tick_size, float(lq.get("last_price") or self.spec.tick_size))
            logger.warning(
                "%s Recovering non-IDLE state %s via %s (short=%s qty=%d @ <=%.2f, long=%s qty=%d @ >=%.2f).",
                self._log_prefix(),
                self.state.status,
                reason,
                self.state.short_tsym,
                self.state.short_filled_qty,
                short_px,
                self.state.long_tsym,
                self.state.long_filled_qty,
                long_px,
            )
            return self._execute_exit(now_ist, short_px, long_px, reason)

        syms = [self.state.short_tsym, self.state.long_tsym]
        if self.state.fut_symbol:
            syms.append(self.state.fut_symbol)
        quotes = self._call_kite("monitor quotes", lambda: self.kite.quote(syms)) or {}
        sq = quotes.get(self.state.short_tsym) or {}
        lq = quotes.get(self.state.long_tsym) or {}
        _, s_ask, _ = extract_bid_ask_oi(sq)
        l_bid, _, _ = extract_bid_ask_oi(lq)

        opt_exp = _coerce_date(self.state.opt_expiry)
        dte_cal = (opt_exp - now_ist.date()).days if opt_exp is not None else 99
        next_mcx_day = _next_mcx_trading_day(now_ist.date())
        is_t_minus_1 = (opt_exp is not None) and (
            opt_exp <= now_ist.date() or (opt_exp <= next_mcx_day and now_ist.time() >= time(18, 0))
        )

        if is_t_minus_1:
            exit_short_px = s_ask or float(sq.get("last_price") or 0.0) or self.state.short_entry_price
            exit_long_px = l_bid or max(self.spec.tick_size, float(lq.get("last_price") or self.spec.tick_size))
            logger.info(
                "%s Exit triggered (EXPIRY_T_MINUS_1): dte=%d, short_px=%.2f, long_px=%.2f.",
                self._log_prefix(),
                dte_cal,
                exit_short_px,
                exit_long_px,
            )
            self.state.pending_exit_reason = "EXPIRY_T_MINUS_1"
            self.save_state()
            return self._execute_exit(now_ist, exit_short_px, exit_long_px, "EXPIRY_T_MINUS_1")

        if s_ask <= 0:
            logger.warning(
                "%s Missing live bid/ask during monitor (%s ask=%.2f, %s bid=%.2f); holding.",
                self._log_prefix(),
                self.state.short_tsym,
                s_ask,
                self.state.long_tsym,
                l_bid,
            )
            return {"action": "HOLD", "note": "Missing live bid/ask during monitor"}

        eff_l_bid = l_bid if l_bid > 0 else 0.0
        spread_buyback = max(0.0, round(s_ask - eff_l_bid, 2))
        if self.state.fut_symbol and self.state.fut_symbol in quotes:
            self.state.last_spot = float((quotes[self.state.fut_symbol] or {}).get("last_price", 0.0) or 0.0)
        self.state.last_spread_buyback = spread_buyback
        self.state.last_checked_at = now_ist.isoformat()
        self.save_state()

        exit_reason = ""
        if spread_buyback <= (1.0 - self.config.tp_pct) * self.state.entry_credit:
            exit_reason = f"TP_{int(round(self.config.tp_pct * 100))}"
        elif spread_buyback >= self.config.sl_mult * self.state.entry_credit:
            exit_reason = "SL_100"

        if not exit_reason:
            logger.debug(
                "%s Holding %s/%s: buyback=%.2f vs entry=%.2f (dte=%d, spot=%.2f).",
                self._log_prefix(),
                self.state.short_tsym,
                self.state.long_tsym,
                spread_buyback,
                self.state.entry_credit,
                dte_cal,
                self.state.last_spot,
            )
            return {"action": "HOLD", "spread_buyback": spread_buyback, "entry_credit": self.state.entry_credit, "dte": dte_cal}

        exit_long_px = l_bid if l_bid > 0 else max(self.spec.tick_size, float(lq.get("last_price") or self.spec.tick_size))
        logger.info(
            "%s Exit triggered (%s): spread_buyback=%.2f vs entry_credit=%.2f (dte=%d, spot=%.2f).",
            self._log_prefix(),
            exit_reason,
            spread_buyback,
            self.state.entry_credit,
            dte_cal,
            self.state.last_spot,
        )
        self.state.pending_exit_reason = exit_reason
        self.save_state()
        return self._execute_exit(now_ist, s_ask, exit_long_px, exit_reason)

    def _execute_exit(
        self,
        now_ist: datetime,
        short_ask: float,
        long_bid: float,
        reason: str,
    ) -> Dict[str, Any]:
        # Snapshot entry parameters before exit_spread resets active state fields
        snap_short = self.state.short_tsym
        snap_long = self.state.long_tsym
        snap_dir = self.state.direction
        snap_type = self.state.opt_type
        snap_lots = self.state.lots or max(self.state.short_filled_qty, self.state.long_filled_qty) or self.config.lots
        snap_short_ent = self.state.short_entry_price
        snap_long_ent = self.state.long_entry_price
        snap_credit = self.state.entry_credit
        snap_entry_time = self.state.entry_time
        snap_opt_expiry = self.state.opt_expiry

        ext = self._call_kite(
            "exit spread",
            lambda: self.executor.exit_spread(self.state, short_ask=short_ask, long_bid=long_bid, reason=reason),
        )
        if not ext.ok:
            logger.warning("%s Exit (%s) pending/incomplete: %s", self._log_prefix(), reason, ext.error)
            return {"action": "EXIT_PENDING", "reason": reason, "error": ext.error}

        if snap_opt_expiry and (
            (self.config.one_trade_per_expiry and reason not in ("CRASH_RECOVERY", "EXIT_RETRY"))
            or (reason == "SL_100" and self.config.block_reentry_on_sl)
        ):
            self.state.blocked_expiry = snap_opt_expiry
            self.save_state()

        missing_leg_fill = (snap_short_ent > 0 and ext.short_fill <= 0) or (snap_long_ent > 0 and ext.long_fill <= 0)
        if (ext.short_fill <= 0 and ext.long_fill <= 0) or missing_leg_fill:
            self._last_skip_log_key = None
            logger.warning(
                "%s Spread EXITED (%s) without complete exit fill prices (short_fill=%.2f, long_fill=%.2f); skipped PnL/ledger recording.",
                self._log_prefix(),
                reason,
                ext.short_fill,
                ext.long_fill,
            )
            if missing_leg_fill:
                self._notify(
                    format_mcx_spread_error(
                        f"Spread {snap_short}/{snap_long} exited ({reason}) to IDLE with incomplete broker fill prices "
                        f"(short={ext.short_fill:.2f}, long={ext.long_fill:.2f}); verify manual/external leg fill."
                    )
                )
            return {
                "action": "EXITED",
                "reason": reason,
                "short_fill": ext.short_fill,
                "long_fill": ext.long_fill,
                "net_pnl": 0.0,
            }

        exit_spread = round(ext.short_fill - ext.long_fill, 2)
        gross_pnl, costs, net_pnl = self._calculate_spread_pnl(
            snap_short_ent,
            snap_long_ent,
            ext.short_fill,
            ext.long_fill,
            snap_lots,
        )
        self._record_closed_trade(
            now_ist,
            reason,
            snap_short,
            snap_long,
            snap_dir,
            snap_type,
            snap_lots,
            snap_credit,
            exit_spread,
            gross_pnl,
            costs,
            net_pnl,
            snap_entry_time,
        )
        self._last_skip_log_key = None
        logger.info(
            "%s Spread EXITED (%s): %s / %s | credit=%.2f -> exit=%.2f | gross=%.2f costs=%.2f net=%.2f | blocked_expiry=%s.",
            self._log_prefix(),
            reason,
            snap_short,
            snap_long,
            snap_credit,
            exit_spread,
            gross_pnl,
            costs,
            net_pnl,
            self.state.blocked_expiry or "-",
        )
        self._notify(
            format_mcx_spread_exit(
                self.config.mode,
                self.spec.name,
                reason,
                snap_short,
                snap_long,
                snap_credit,
                exit_spread,
                net_pnl,
                costs,
            )
        )
        return {"action": "EXITED", "reason": reason, "net_pnl": net_pnl, "costs": costs}

    def _evaluate_entry(self, now_ist: datetime) -> Dict[str, Any]:
        entry_t = time.fromisoformat(self.config.entry_time_ist)
        if now_ist.time() < entry_t:
            logger.debug("%s Before entry time %s (now=%s).", self._log_prefix(), self.config.entry_time_ist, now_ist.strftime("%H:%M:%S"))
            return {"action": "IDLE", "reason": f"Before entry time {self.config.entry_time_ist}"}

        if self._last_entry_fail_at is not None and 0.0 <= (now_ist - self._last_entry_fail_at).total_seconds() < 300.0:
            return {"action": "IDLE", "reason": "Entry failure cooldown active"}

        today = now_ist.date()
        instruments = self._get_mcx_instruments(today)
        pair: Optional[McxContractPair] = resolve_goldm_contracts(
            instruments,
            self.spec.name,
            today=today,
            dte_min=self.config.dte_min,
            dte_max=self.config.dte_max,
        )
        if pair is None:
            msg = f"No {self.spec.name} expiry in {self.config.dte_min}-{self.config.dte_max} DTE"
            self._log_skip_gate(today, "ENTRY_IDLE", msg)
            return {"action": "IDLE", "reason": msg}
        if self.state.blocked_expiry == pair.opt_expiry.isoformat() and (
            self.config.one_trade_per_expiry or self.config.block_reentry_on_sl
        ):
            msg = f"Already traded expiry {self.state.blocked_expiry}"
            self._log_skip_gate(today, "ENTRY_IDLE", msg)
            return {"action": "IDLE", "reason": msg}

        hist = self._call_kite(
            "daily history",
            lambda: self.kite.historical_data(pair.fut_token, today - timedelta(days=90), today, "day"),
        )
        prior_closes = [
            float(bar["close"])
            for bar in (hist or [])
            if (_coerce_date(bar.get("date")) or today) < today and float(bar.get("close", 0.0) or 0.0) > 0
        ]
        fut_quote = self._call_kite("fut ltp", lambda: self.kite.ltp(pair.fut_symbol))
        live_spot = float((fut_quote or {}).get(pair.fut_symbol, {}).get("last_price", 0.0) or 0.0)
        direction, ema20, prev_ema20 = compute_ema20_signal(prior_closes, live_spot)
        if direction is None:
            msg = f"No EMA20 trend alignment (spot={live_spot}, ema20={ema20})"
            self._log_skip_gate(today, "ENTRY_IDLE", f"{msg}, prev_ema20={prev_ema20}")
            return {"action": "IDLE", "reason": msg}

        opt_type = "PE" if direction == "BULL" else "CE"
        short_k, long_k = solve_credit_spread_strikes(live_spot, opt_type, self.spec.strike_step)
        short_tsym = find_option_tradingsymbol(instruments, self.spec.name, pair.opt_expiry, opt_type, short_k)
        long_tsym = find_option_tradingsymbol(instruments, self.spec.name, pair.opt_expiry, opt_type, long_k)
        if not short_tsym or not long_tsym:
            msg = f"Missing option symbols for {opt_type} {short_k}/{long_k}"
            self._log_skip_gate(today, "ENTRY_MISSING_SYMBOLS", f"{msg} (expiry={pair.opt_expiry.isoformat()})", level=logging.WARNING)
            return {"action": "IDLE", "reason": msg}

        opt_quotes = self._call_kite("option quotes", lambda: self.kite.quote([short_tsym, long_tsym]))
        sq = (opt_quotes or {}).get(short_tsym) or {}
        lq = (opt_quotes or {}).get(long_tsym) or {}
        ok, liq_reason, expected_credit = validate_spread_liquidity(
            sq,
            lq,
            max_spread_pct=self.config.max_spread_pct,
            min_oi=self.config.min_oi,
            wing_width=abs(short_k - long_k),
            min_credit_width_ratio=self.config.min_credit_width_ratio,
            min_credit_abs=self.config.min_credit_abs,
        )
        dte_cal = (pair.opt_expiry - today).days
        if not ok:
            self._log_skip_gate(
                today,
                "SKIPPED_LIQUIDITY",
                f"{liq_reason} ({short_tsym}/{long_tsym}, dte={dte_cal})",
                level=logging.WARNING,
            )
            return {"action": "SKIPPED_LIQUIDITY", "reason": liq_reason}

        s_bid, s_ask, _ = extract_bid_ask_oi(sq)
        l_bid, l_ask, _ = extract_bid_ask_oi(lq)
        candidate = SpreadCandidate(
            direction=direction,
            opt_type=opt_type,
            short_tsym=short_tsym,
            long_tsym=long_tsym,
            short_strike=short_k,
            long_strike=long_k,
            short_bid=s_bid,
            short_ask=s_ask,
            long_bid=l_bid,
            long_ask=l_ask,
            expected_credit=expected_credit,
            spot=live_spot,
            ema20=ema20,
            prev_ema20=prev_ema20,
            dte_cal=dte_cal,
        )

        self.state.mode = self.config.mode
        self.state.opt_expiry = pair.opt_expiry.isoformat()
        self.state.fut_symbol = pair.fut_symbol
        self.state.entry_time = now_ist.isoformat()
        self.state.last_spot = live_spot
        logger.info(
            "%s Entry signal %s: spot=%.2f ema20=%.2f prev_ema20=%.2f dte=%d | %s / %s | exp_credit=%.2f lots=%d.",
            self._log_prefix(),
            direction,
            live_spot,
            ema20,
            prev_ema20,
            dte_cal,
            short_tsym,
            long_tsym,
            expected_credit,
            self.config.lots,
        )
        ent = self._call_kite(
            "enter spread",
            lambda: self.executor.enter_spread(self.state, candidate, lots=self.config.lots),
        )
        if not ent.ok:
            self._last_entry_fail_at = now_ist
            logger.warning(
                "%s Spread entry failed (%s %s/%s): %s",
                self._log_prefix(),
                direction,
                short_tsym,
                long_tsym,
                ent.error,
            )
            self._notify(format_mcx_spread_error(f"Entry failed: {ent.error}"))
            return {"action": "ENTRY_FAILED", "error": ent.error}

        self._last_entry_fail_at = None
        if not self.state.extra.get("entry_alert_sent"):
            self.state.extra["entry_alert_sent"] = True
            self.save_state()

        self._last_skip_log_key = None
        logger.info(
            "%s Spread ENTERED (%s): %s / %s | lots=%d | credit=%.2f | dte=%d.",
            self._log_prefix(),
            direction,
            short_tsym,
            long_tsym,
            self.config.lots,
            self.state.entry_credit,
            dte_cal,
        )
        self._notify(
            format_mcx_spread_entry(
                self.config.mode,
                self.spec.name,
                direction,
                short_tsym,
                long_tsym,
                self.config.lots,
                self.state.entry_credit,
                live_spot,
                ema20,
                dte_cal,
            )
        )
        return {
            "action": "ENTERED",
            "direction": direction,
            "short_tsym": short_tsym,
            "long_tsym": long_tsym,
            "credit": self.state.entry_credit,
        }

    def step(self, now_ist: Optional[datetime] = None) -> Dict[str, Any]:
        """Execute one deterministic poll step of the MCX GOLDM credit spread desk."""
        cur = now_ist or datetime.now(_IST).replace(tzinfo=None)
        is_open, session_reason = is_mcx_session_open(cur, ignore_holidays=self.config.ignore_holidays)
        if not is_open:
            logger.debug("%s Session closed (%s).", self._log_prefix(), session_reason)
            return {"action": "SESSION_CLOSED", "reason": session_reason}

        try:
            if self.state.status != "IDLE":
                return self._manage_active_position(cur)
            return self._evaluate_entry(cur)
        except (OSError, KeyError, TypeError, ValueError, AttributeError, RuntimeError, KiteException, requests.RequestException) as exc:
            logger.exception("%s Desk step error: %s", self._log_prefix(), exc)
            self._notify(format_mcx_spread_error(str(exc)))
            return {"action": "ERROR", "error": str(exc)}
