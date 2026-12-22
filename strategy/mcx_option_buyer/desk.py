"""MCX Bullion Regime-Aligned Donchian Option-Buying Desk orchestrator."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from kiteconnect.exceptions import KiteException
import requests

from notifications.formatters import (
    format_mcx_buyer_entry,
    format_mcx_buyer_error,
    format_mcx_buyer_exit,
    format_state_fallback_warning,
)
from strategy.broker_utils import strip_exchange_prefix
from strategy.holidays import is_mcx_market_open
from strategy.ledger import append_trade_ledger
from strategy.mcx_option_buyer.executor import McxOptionBuyerExecutor
from strategy.mcx_option_buyer.models import (
    McxOptionBuyerConfig,
    OptionBuyerDeskState,
    OptionBuyerPositionState,
)
from strategy.mcx_option_buyer.signals import (
    BreakoutCandidate,
    DailyRegimeContext,
    evaluate_breakout_signal,
    evaluate_chandelier_on_completed_bars,
    evaluate_daily_regime_and_iv,
    find_option_tradingsymbol,
    resolve_option_and_futures,
    solve_itm_strike,
    validate_long_option_liquidity,
)
from strategy.mcx_option_buyer.specs import (
    McxOptionBuyerSpec,
    compute_mcx_option_leg_charges,
    get_mcx_option_buyer_spec,
)
from strategy.mcx_spreads.desk import McxQuoteFeed
from strategy.mcx_spreads.signals import _coerce_date, extract_bid_ask_oi
from strategy.protocols import OrderExecutionPort, PositionBook, SessionRefresher
from strategy.state_store import JsonStateStore

logger = logging.getLogger("strategy.mcx_option_buyer.desk")
_IST = ZoneInfo("Asia/Kolkata")


class McxOptionBuyerDesk:
    """Manages regime-aligned MCX Bullion long-option breakout positions in PAPER or LIVE mode."""

    def __init__(
        self,
        kite: McxQuoteFeed,
        order_manager: OrderExecutionPort,
        config: Optional[McxOptionBuyerConfig] = None,
        notifier: Optional[Any] = None,
        state_store: Optional[JsonStateStore] = None,
        session_refresher: Optional[SessionRefresher] = None,
        ledger_path: Optional[Path] = None,
        executors: Optional[Dict[str, McxOptionBuyerExecutor]] = None,
    ) -> None:
        self.kite = kite
        self.order_manager = order_manager
        self.config = config or McxOptionBuyerConfig()
        self.specs: Dict[str, McxOptionBuyerSpec] = {
            sym: get_mcx_option_buyer_spec(sym) for sym in self.config.symbols
        }
        self.notifier = notifier
        self.session_refresher = session_refresher
        self.ledger_path = ledger_path or Path("data/mcx_option_buyer_ledger.csv")
        self.state_store = state_store or JsonStateStore(
            self.config.state_file,
            on_fallback=self._handle_state_fallback,
        )
        self.executors: Dict[str, McxOptionBuyerExecutor] = executors or {
            sym: McxOptionBuyerExecutor(
                order_manager=self.order_manager,
                spec=spec,
                state_store=self.state_store,
                product=self.config.product,
            )
            for sym, spec in self.specs.items()
        }
        self.state = OptionBuyerDeskState(
            mode=self.config.mode,
            strategy_mode=self.config.strategy_mode,
        )
        self._instruments_cache_date: Optional[date] = None
        self._instruments_cache: List[Dict[str, Any]] = []
        self._last_skip_log_key: Dict[str, Tuple[date, str, str]] = {}
        self._empty_reconcile_count: Dict[str, int] = {}
        self._last_entry_fail_at: Dict[str, datetime] = {}
        self.load_state()

    def _log_prefix(self, symbol: str = "") -> str:
        sym_part = f" | {symbol}" if symbol else ""
        return f"[{self.config.mode} | {self.config.strategy_mode}{sym_part}]"

    def _log_skip_gate(self, symbol: str, day: date, action: str, detail: str, level: int = logging.INFO) -> None:
        key = (day, action, detail)
        if self._last_skip_log_key.get(symbol) != key:
            logger.log(level, "%s %s: %s", self._log_prefix(symbol), action, detail)
            self._last_skip_log_key[symbol] = key
        else:
            logger.debug("%s %s: %s", self._log_prefix(symbol), action, detail)

    def _handle_state_fallback(self, primary: Path, err: Exception, fallback: Path) -> None:
        logger.warning("%s Primary state save failed at %s (%s); fell back to %s.", self._log_prefix(), primary, err, fallback)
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
        if not raw:
            logger.info("%s Initialized fresh IDLE state (%s).", self._log_prefix(), self.state_store.state_file)
            return
        loaded = OptionBuyerDeskState.from_dict(raw)
        if loaded.mode and loaded.mode != self.config.mode:
            logger.warning(
                "%s State mode mismatch (state=%s vs desk=%s); resetting to fresh IDLE state.",
                self._log_prefix(),
                loaded.mode,
                self.config.mode,
            )
            self.state = OptionBuyerDeskState(mode=self.config.mode, strategy_mode=self.config.strategy_mode)
            return
        self.state = loaded
        self.state.mode = self.config.mode
        self.state.strategy_mode = self.config.strategy_mode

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

    def _fetch_continuous_daily(self, fut_token: int, start_dt: datetime, end_dt: datetime) -> List[Dict[str, Any]]:
        def _call() -> List[Dict[str, Any]]:
            try:
                return list(self.kite.historical_data(fut_token, start_dt, end_dt, "day", continuous=True) or [])
            except TypeError:
                return list(self.kite.historical_data(fut_token, start_dt, end_dt, "day") or [])

        return self._call_kite("continuous daily history", _call)

    def _fetch_intraday_bars(self, fut_token: int, start_dt: datetime, end_dt: datetime) -> List[Dict[str, Any]]:
        interval = self.config.bar_interval
        return list(self._call_kite(f"{interval} history", lambda: self.kite.historical_data(fut_token, start_dt, end_dt, interval)) or [])

    def _reconcile_live_position(self, pos: OptionBuyerPositionState) -> bool:
        """Verify live Kite MCX long position matches local state; return True if still open."""
        if self.config.mode != "LIVE" or not isinstance(self.kite, PositionBook):
            return True
        pos_book = self._call_kite("positions", self.kite.positions)
        if not isinstance(pos_book, dict) or pos_book.get("net") is None:
            return True

        net_rows = pos_book.get("net") or []
        opt_bare = strip_exchange_prefix(pos.opt_tsym).upper()
        if not net_rows:
            cnt = self._empty_reconcile_count.get(pos.symbol, 0) + 1
            self._empty_reconcile_count[pos.symbol] = cnt
            if cnt < 2:
                logger.warning("%s Reconciliation: empty net list (%d/2); holding state.", self._log_prefix(pos.symbol), cnt)
                return True
            self._empty_reconcile_count[pos.symbol] = 0
            pos.reset_active_leg()
            self.save_state()
            self._notify(format_mcx_buyer_error(pos.symbol, f"Reset {opt_bare}: empty net positions across {cnt} polls."))
            return False

        self._empty_reconcile_count[pos.symbol] = 0
        broker_qty = 0
        for row in net_rows:
            if str(row.get("exchange", "")).upper() != "MCX":
                continue
            if str(row.get("tradingsymbol", "")).upper() == opt_bare:
                broker_qty += int(row.get("quantity", 0) or 0)

        if broker_qty < 0:
            logger.warning("%s LIVE sign mismatch on %s: broker_qty=%d < 0; preserving state.", self._log_prefix(pos.symbol), opt_bare, broker_qty)
            return True
        if broker_qty == 0:
            logger.warning("%s LIVE position flat at broker for %s; resetting state to IDLE.", self._log_prefix(pos.symbol), opt_bare)
            pos.reset_active_leg()
            self.save_state()
            self._notify(format_mcx_buyer_error(pos.symbol, f"{opt_bare} flat at broker; local state reset to IDLE."))
            return False
        if broker_qty != pos.filled_qty:
            logger.warning("%s LIVE sync %s: local=%d -> broker=%d", self._log_prefix(pos.symbol), opt_bare, pos.filled_qty, broker_qty)
            pos.filled_qty = broker_qty
            pos.lots = broker_qty
            self.save_state()
        return True

    def _calculate_trade_pnl(
        self,
        spec: McxOptionBuyerSpec,
        entry_px: float,
        exit_px: float,
        lots: int,
    ) -> Tuple[float, float, float]:
        mult = spec.contract_multiplier
        gross = round((exit_px - entry_px) * mult * lots, 2)
        fees = (
            compute_mcx_option_leg_charges("BUY", entry_px, mult, lots)["total"]
            + compute_mcx_option_leg_charges("SELL", exit_px, mult, lots)["total"]
        )
        costs = round(fees, 2)
        return gross, costs, round(gross - costs, 2)

    def _execute_exit(
        self,
        pos: OptionBuyerPositionState,
        spec: McxOptionBuyerSpec,
        executor: McxOptionBuyerExecutor,
        now_ist: datetime,
        bid_px: float,
        reason: str,
    ) -> Dict[str, Any]:
        snap_tsym = pos.opt_tsym
        snap_dir = pos.direction
        snap_opt_type = pos.opt_type
        snap_entry_px = pos.entry_price
        snap_entry_time = pos.entry_time
        snap_lots = max(1, pos.filled_qty or pos.lots)

        res = executor.exit_long(pos, bid_px, reason, self.save_state)
        if not res.ok:
            return {"action": "EXIT_PENDING", "symbol": spec.name, "reason": reason, "error": res.error}

        exit_px = res.fill_price
        gross_pnl, costs, net_pnl = self._calculate_trade_pnl(spec, snap_entry_px, exit_px, snap_lots)
        trade_rec = {
            "date": now_ist.date().isoformat(),
            "symbol": spec.name,
            "mode": self.config.mode,
            "strategy_mode": self.config.strategy_mode,
            "direction": snap_dir,
            "opt_type": snap_opt_type,
            "opt_tsym": snap_tsym,
            "lots": snap_lots,
            "entry_price": snap_entry_px,
            "exit_price": round(exit_px, 2),
            "gross_pnl": gross_pnl,
            "total_costs": costs,
            "net_pnl": net_pnl,
            "exit_reason": reason,
            "entry_time": snap_entry_time,
            "exit_time": now_ist.isoformat(),
        }
        self.state.closed_trades.append(trade_rec)
        self.save_state()
        append_trade_ledger(
            {
                "date": now_ist.date().isoformat(),
                "desk": f"MCX_{spec.name}_BUY_{self.config.strategy_mode}",
                "mode": self.config.mode,
                "direction": snap_dir,
                "instrument": snap_tsym,
                "lots": snap_lots,
                "quantity": snap_lots * spec.contract_multiplier,
                "entry_time": snap_entry_time,
                "exit_time": now_ist.isoformat(),
                "entry_price": snap_entry_px,
                "exit_price": round(exit_px, 2),
                "why_taken": f"DONCHIAN_IV80_{snap_dir}",
                "exit_reason": reason,
                "realized_pnl": net_pnl,
            },
            ledger_path=self.ledger_path,
        )
        self._notify(
            format_mcx_buyer_exit(
                mode=self.config.mode,
                strategy_mode=self.config.strategy_mode,
                symbol=spec.name,
                reason=reason,
                opt_tsym=snap_tsym,
                lots=snap_lots,
                entry_px=snap_entry_px,
                exit_px=exit_px,
                net_pnl=net_pnl,
                costs=costs,
            )
        )
        return {"action": "EXITED", "symbol": spec.name, "reason": reason, "net_pnl": net_pnl, "costs": costs}

    def _manage_active_position(
        self,
        pos: OptionBuyerPositionState,
        spec: McxOptionBuyerSpec,
        executor: McxOptionBuyerExecutor,
        now_ist: datetime,
    ) -> Dict[str, Any]:
        resolved, err = executor.reconcile_unresolved_order(pos, self.save_state)
        if not resolved:
            return {"action": "WAITING_ORDER", "symbol": spec.name, "error": err}

        if pos.status == "EXITING" and pos.filled_qty == 0 and pos.exit_filled_qty > 0:
            reason = pos.pending_exit_reason or "EXIT_RECONCILED"
            return self._execute_exit(pos, spec, executor, now_ist, pos.exit_price, reason)

        if pos.status == "OPEN" and pos.best_spot <= 0 and pos.entry_spot > 0:
            pos.best_spot = pos.entry_spot

        if not self._reconcile_live_position(pos):
            return {"action": "RECONCILED_FLAT", "symbol": spec.name}

        if pos.status == "IDLE":
            return {"action": "IDLE", "symbol": spec.name}

        syms = [pos.opt_tsym] + ([pos.fut_symbol] if pos.fut_symbol else [])
        quotes = self._call_kite("monitor quotes", lambda: self.kite.quote(syms)) or {}
        oq = quotes.get(pos.opt_tsym) or {}
        bid, _, _ = extract_bid_ask_oi(oq)
        ltp_opt = float(oq.get("last_price") or 0.0)
        mark_bid = bid if bid > 0 else ltp_opt

        if pos.status in ("ENTERING", "EXITING"):
            reason = pos.pending_exit_reason or ("CRASH_RECOVERY" if pos.status == "ENTERING" else "EXIT_RETRY")
            return self._execute_exit(pos, spec, executor, now_ist, mark_bid or pos.entry_price, reason)

        if pos.fut_symbol and pos.fut_symbol in quotes:
            fut_ltp = float((quotes[pos.fut_symbol] or {}).get("last_price") or 0.0)
            if fut_ltp > 0:
                pos.last_spot = fut_ltp
        if mark_bid > 0:
            pos.last_opt_bid = mark_bid
        pos.last_checked_at = now_ist.isoformat()

        # 1. Hard Option Premium Stop-Loss (-28% default) evaluated on live bid
        sl_level = pos.entry_price * (1.0 - self.config.hard_opt_sl_pct)
        if mark_bid > 0 and mark_bid <= sl_level:
            self.save_state()
            return self._execute_exit(pos, spec, executor, now_ist, mark_bid, "HARD_OPT_SL")

        # 2. Intraday Square-off & Pre-Expiry Protection
        today = now_ist.date()
        sq_time = time.fromisoformat(self.config.intraday_squareoff_ist)
        if self.config.is_intraday and now_ist.time() >= sq_time:
            self.save_state()
            return self._execute_exit(pos, spec, executor, now_ist, mark_bid or pos.entry_price, "INTRADAY_EOD")

        opt_exp = _coerce_date(pos.opt_expiry)
        if opt_exp is not None and (opt_exp - today).days <= self.config.pre_expiry_exit_dte:
            self.save_state()
            return self._execute_exit(pos, spec, executor, now_ist, mark_bid or pos.entry_price, "PRE_EXPIRY")

        # 3. Completed-bar ATR Chandelier Trail & Max-Bars Time Stop
        if pos.fut_token > 0:
            lookback_days = 14 if self.config.is_intraday else 10
            daily_bars = self._fetch_continuous_daily(pos.fut_token, now_ist - timedelta(days=90), now_ist)
            regime = evaluate_daily_regime_and_iv(
                daily_bars,
                today=today,
                iv_ratio_to_hv20=spec.iv_ratio_to_hv20,
                default_iv=spec.default_iv,
                iv_percentile_cap=self.config.iv_percentile_cap,
            )
            prev_cont = regime.prev_cont_close if regime is not None else pos.entry_spot
            raw_intra = self._fetch_intraday_bars(pos.fut_token, now_ist - timedelta(days=lookback_days), now_ist)
            chan_hit, new_best, new_bars, latest_bar_ts = evaluate_chandelier_on_completed_bars(
                raw_intraday_bars=raw_intra,
                entry_bar_ts=pos.entry_bar_ts,
                last_checked_bar_ts=pos.last_bar_ts or pos.entry_bar_ts,
                opt_type=pos.opt_type,
                best_spot=pos.best_spot,
                atr_mult=self.config.chandelier_atr_mult,
                now_ist=now_ist,
                is_intraday=self.config.is_intraday,
                today=today,
                prev_cont_close=prev_cont,
            )
            pos.best_spot = new_best
            pos.bars_held += new_bars
            pos.last_bar_ts = latest_bar_ts
            self.save_state()

            if chan_hit:
                return self._execute_exit(pos, spec, executor, now_ist, mark_bid or pos.entry_price, "ATR_TRAIL")
            if pos.bars_held >= self.config.max_bars_hold:
                return self._execute_exit(pos, spec, executor, now_ist, mark_bid or pos.entry_price, "TIME_STOP")

        self.save_state()
        return {"action": "HOLD", "symbol": spec.name, "opt_tsym": pos.opt_tsym, "bid": mark_bid}

    def _evaluate_entry(
        self,
        pos: OptionBuyerPositionState,
        spec: McxOptionBuyerSpec,
        executor: McxOptionBuyerExecutor,
        now_ist: datetime,
    ) -> Dict[str, Any]:
        today = now_ist.date()
        last_fail = self._last_entry_fail_at.get(spec.name)
        if last_fail is not None and 0.0 <= (now_ist - last_fail).total_seconds() < 300.0:
            return {"action": "IDLE", "symbol": spec.name, "reason": "Entry failure cooldown active"}

        if self.config.is_intraday and now_ist.time() >= time(21, 0):
            return {"action": "IDLE", "symbol": spec.name, "reason": "Past intraday entry cutoff 21:00 IST"}

        instruments = self._get_mcx_instruments(today)
        pair = resolve_option_and_futures(instruments, spec.name, today=today, min_dte=self.config.min_dte)
        if pair is None:
            msg = f"No {spec.name} expiry with >= {self.config.min_dte} DTE"
            self._log_skip_gate(spec.name, today, "ENTRY_IDLE", msg)
            return {"action": "IDLE", "symbol": spec.name, "reason": msg}

        daily_bars = self._fetch_continuous_daily(pair.fut_token, now_ist - timedelta(days=150), now_ist)
        regime: Optional[DailyRegimeContext] = evaluate_daily_regime_and_iv(
            daily_bars=daily_bars,
            today=today,
            iv_ratio_to_hv20=spec.iv_ratio_to_hv20,
            default_iv=spec.default_iv,
            iv_percentile_cap=self.config.iv_percentile_cap,
        )
        if regime is None:
            return {"action": "IDLE", "symbol": spec.name, "reason": "Insufficient daily history for EMA40/HV20"}
        if not regime.iv_ok:
            msg = f"IV {regime.est_iv:.1%} > q{int(self.config.iv_percentile_cap*100)} ({regime.iv_q80:.1%})"
            self._log_skip_gate(spec.name, today, "IV_HIGH_SKIP", msg)
            return {"action": "IDLE", "symbol": spec.name, "reason": msg}

        intra_days = 25 if self.config.is_intraday else 16
        raw_intra = self._fetch_intraday_bars(pair.fut_token, now_ist - timedelta(days=intra_days), now_ist)
        sig = evaluate_breakout_signal(raw_intra, regime, is_intraday=self.config.is_intraday, now_ist=now_ist, today=today)
        if sig is None:
            return {"action": "IDLE", "symbol": spec.name, "reason": "No breakout trigger"}

        direction, spot_close, atr14, bar_ts_iso = sig
        if pos.last_signal_bar_ts == bar_ts_iso:
            return {"action": "IDLE", "symbol": spec.name, "reason": f"Bar {bar_ts_iso} already processed"}

        opt_type = "CE" if direction == "BULL" else "PE"
        strike = solve_itm_strike(spot_close, opt_type, spec.strike_step, itm_steps=self.config.itm_steps)
        opt_tsym = find_option_tradingsymbol(instruments, spec.name, pair.opt_expiry, opt_type, strike)
        if not opt_tsym:
            msg = f"Missing option contract {opt_type} {strike} exp={pair.opt_expiry}"
            self._log_skip_gate(spec.name, today, "MISSING_OPTION", msg, level=logging.WARNING)
            return {"action": "IDLE", "symbol": spec.name, "reason": msg}

        opt_quotes = self._call_kite("option quote", lambda: self.kite.quote([opt_tsym])) or {}
        oq = opt_quotes.get(opt_tsym) or {}
        ok, liq_reason, bid, ask, oi = validate_long_option_liquidity(
            oq,
            max_spread_pct=self.config.max_spread_pct,
            min_oi=self.config.min_oi,
            min_premium=self.config.min_premium,
        )
        if not ok:
            self._log_skip_gate(spec.name, today, "SKIPPED_LIQUIDITY", f"{liq_reason} ({opt_tsym})", level=logging.WARNING)
            return {"action": "SKIPPED_LIQUIDITY", "symbol": spec.name, "reason": liq_reason}

        dte_cal = (pair.opt_expiry - today).days
        candidate = BreakoutCandidate(
            symbol=spec.name,
            direction=direction,
            opt_type=opt_type,
            opt_tsym=opt_tsym,
            strike=strike,
            opt_expiry=pair.opt_expiry,
            fut_symbol=pair.fut_symbol,
            fut_token=pair.fut_token,
            dte_cal=dte_cal,
            bid=bid,
            ask=ask,
            oi=oi,
            spot=spot_close,
            atr14=atr14,
            est_iv=regime.est_iv,
            iv_q80=regime.iv_q80,
            signal_bar_ts=bar_ts_iso,
        )

        pos.mode = self.config.mode
        pos.opt_expiry = pair.opt_expiry.isoformat()
        pos.fut_symbol = pair.fut_symbol
        pos.fut_token = pair.fut_token
        pos.entry_time = now_ist.isoformat()
        pos.entry_spot = spot_close
        pos.entry_bar_ts = bar_ts_iso
        pos.last_bar_ts = bar_ts_iso
        pos.last_signal_bar_ts = bar_ts_iso
        pos.bars_held = 0

        ent = executor.enter_long(pos, candidate, lots=self.config.lots, desk_state_saver=self.save_state)
        if not ent.ok:
            self._last_entry_fail_at[spec.name] = now_ist
            self._notify(format_mcx_buyer_error(spec.name, f"Entry failed ({opt_tsym}): {ent.error}"))
            return {"action": "ENTRY_FAILED", "symbol": spec.name, "error": ent.error}

        self._last_entry_fail_at.pop(spec.name, None)
        self._last_skip_log_key.pop(spec.name, None)
        pos.entry_fee = compute_mcx_option_leg_charges("BUY", ent.fill_price, spec.contract_multiplier, ent.filled_qty)["total"]
        self.save_state()

        self._notify(
            format_mcx_buyer_entry(
                mode=self.config.mode,
                strategy_mode=self.config.strategy_mode,
                symbol=spec.name,
                direction=direction,
                opt_tsym=opt_tsym,
                lots=ent.filled_qty,
                fill_px=ent.fill_price,
                hard_sl_px=round(ent.fill_price * (1.0 - self.config.hard_opt_sl_pct), 2),
                spot=spot_close,
                dte_cal=dte_cal,
                est_iv=regime.est_iv,
            )
        )
        return {
            "action": "ENTERED",
            "symbol": spec.name,
            "direction": direction,
            "opt_tsym": opt_tsym,
            "fill_price": ent.fill_price,
            "lots": ent.filled_qty,
        }

    def step(self, now_ist: Optional[datetime] = None) -> Dict[str, Any]:
        """Execute one deterministic poll step across all configured MCX Bullion symbols."""
        cur = now_ist or datetime.now(_IST).replace(tzinfo=None)
        is_open, session_reason = is_mcx_market_open(now=cur, ignore_holidays=self.config.ignore_holidays)
        if not is_open:
            logger.debug("%s Session closed (%s).", self._log_prefix(), session_reason)
            return {"action": "SESSION_CLOSED", "reason": session_reason}

        results: Dict[str, Any] = {}
        try:
            for sym in self.config.symbols:
                spec = self.specs[sym]
                executor = self.executors[sym]
                pos = self.state.get_position(sym, spec.contract_multiplier, self.config.mode)
                if pos.status != "IDLE":
                    results[sym] = self._manage_active_position(pos, spec, executor, cur)
                else:
                    results[sym] = self._evaluate_entry(pos, spec, executor, cur)
            return {"action": "OK", "results": results}
        except (OSError, KeyError, TypeError, ValueError, AttributeError, RuntimeError, KiteException, requests.RequestException) as exc:
            logger.exception("%s Desk step error: %s", self._log_prefix(), exc)
            self._notify(format_mcx_buyer_error("ALL", str(exc)))
            return {"action": "ERROR", "error": str(exc), "results": results}
