"""0-DTE NIFTY (NFO) & SENSEX (BFO) Gamma-Blast Scanner and Long-Option Desk."""
from __future__ import annotations

import csv
from datetime import date, datetime, time, timedelta
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple, runtime_checkable
from zoneinfo import ZoneInfo

from kiteconnect.exceptions import KiteException
import requests

from notifications.formatters import (
    format_gamma_buyer_entry,
    format_gamma_buyer_error,
    format_gamma_buyer_exit,
    format_gamma_buyer_scale_out,
    format_state_fallback_warning,
)
from strategy.broker_utils import strip_exchange_prefix
from strategy.holidays import is_market_open
from strategy.index_gamma_buyer.executor import IndexGammaBuyerExecutor
from strategy.index_gamma_buyer.models import (
    GammaBuyerDeskState,
    GammaBuyerPositionState,
    IndexGammaBuyerConfig,
)
from strategy.index_gamma_buyer.signals import (
    GammaBlastCandidate,
    check_oi_unwinding,
    check_option_volume_surge,
    evaluate_gamma_exit,
    evaluate_spot_ema_exit,
    find_day_hl_5m_breakout,
    find_option_contract_meta,
    find_spot_coil_breakout,
    resolve_zero_dte_expiry,
    solve_strike_for_offset,
    validate_gamma_contract_quote,
)
from strategy.index_gamma_buyer.specs import (
    IndexGammaBuyerSpec,
    calculate_long_option_costs,
    get_index_gamma_buyer_spec,
)
from strategy.ledger import append_trade_ledger
from strategy.mcx_spreads.signals import extract_bid_ask_oi
from strategy.protocols import OrderExecutionPort, PositionBook, SessionRefresher
from strategy.state_store import JsonStateStore

logger = logging.getLogger("strategy.index_gamma_buyer.desk")
_IST = ZoneInfo("Asia/Kolkata")
_SNAPSHOT_COLUMNS = [
    "timestamp",
    "symbol",
    "spot",
    "opt_tsym",
    "opt_type",
    "strike",
    "expiry",
    "ltp",
    "bid",
    "ask",
    "volume",
    "oi",
]


@runtime_checkable
class IndexQuoteFeed(Protocol):
    """Minimal broker port required for live index/option quotes, 1m bars, and instruments."""

    def ltp(self, *instruments: Any) -> Dict[str, Any]: ...

    def quote(self, *instruments: Any) -> Dict[str, Any]: ...

    def historical_data(self, *args: Any, **kwargs: Any) -> Any: ...

    def instruments(self, exchange: Optional[str] = None) -> List[Dict[str, Any]]: ...


class IndexGammaBuyerDesk:
    """Scans NIFTY (NFO) and SENSEX (BFO) on 0-DTE afternoons for gamma blasts (--paper default)."""

    def __init__(
        self,
        kite: IndexQuoteFeed,
        order_manager: OrderExecutionPort,
        config: Optional[IndexGammaBuyerConfig] = None,
        notifier: Optional[Any] = None,
        state_store: Optional[JsonStateStore] = None,
        session_refresher: Optional[SessionRefresher] = None,
        ledger_path: Optional[Path] = None,
        snapshot_dir: Optional[Path] = None,
        executors: Optional[Dict[str, IndexGammaBuyerExecutor]] = None,
    ) -> None:
        self.kite = kite
        self.order_manager = order_manager
        self.config = config or IndexGammaBuyerConfig()
        self.specs: Dict[str, IndexGammaBuyerSpec] = {
            sym: get_index_gamma_buyer_spec(sym) for sym in self.config.symbols
        }
        self.notifier = notifier
        self.session_refresher = session_refresher
        self.ledger_path = ledger_path or Path("data/index_gamma_buyer_ledger.csv")
        self.snapshot_dir = snapshot_dir or Path("data")
        self.state_store = state_store or JsonStateStore(
            self.config.state_file,
            on_fallback=self._handle_state_fallback,
        )
        self.executors: Dict[str, IndexGammaBuyerExecutor] = executors or {
            sym: IndexGammaBuyerExecutor(
                order_manager=self.order_manager,
                spec=spec,
                product=self.config.product,
            )
            for sym, spec in self.specs.items()
        }
        self.state = GammaBuyerDeskState(mode=self.config.mode)
        self._instruments_cache: Dict[str, Tuple[date, List[Dict[str, Any]]]] = {}
        self._last_skip_log_key: Dict[str, Tuple[date, str, str]] = {}
        self._empty_reconcile_count: Dict[str, int] = {}
        self._last_entry_fail_at: Dict[str, datetime] = {}
        self.load_state()

    def _log_prefix(self, symbol: str = "") -> str:
        sym_part = f" | {symbol}" if symbol else ""
        return f"[{self.config.mode} | GAMMA{sym_part}]"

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
        loaded = GammaBuyerDeskState.from_dict(raw)
        if loaded.mode and loaded.mode != self.config.mode:
            logger.warning(
                "%s State mode mismatch (state=%s vs desk=%s); resetting to fresh IDLE state.",
                self._log_prefix(),
                loaded.mode,
                self.config.mode,
            )
            self.state = GammaBuyerDeskState(mode=self.config.mode)
            return
        self.state = loaded
        self.state.mode = self.config.mode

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

    def _get_exchange_instruments(self, exchange: str, today: date) -> List[Dict[str, Any]]:
        cached = self._instruments_cache.get(exchange)
        if cached is not None and cached[0] == today and cached[1]:
            return cached[1]
        rows = list(self._call_kite(f"{exchange} instruments", lambda: self.kite.instruments(exchange)) or [])
        self._instruments_cache[exchange] = (today, rows)
        return rows

    def _fetch_bars(
        self, token: int, start_dt: datetime, end_dt: datetime, interval: str, label: str
    ) -> List[Dict[str, Any]]:
        return list(
            self._call_kite(label, lambda: self.kite.historical_data(token, start_dt, end_dt, interval)) or []
        )

    def _fetch_1m_bars(self, token: int, start_dt: datetime, end_dt: datetime, label: str) -> List[Dict[str, Any]]:
        return self._fetch_bars(token, start_dt, end_dt, "minute", label)

    def _reconcile_live_position(self, pos: GammaBuyerPositionState) -> bool:
        """Verify live Kite long position matches local state; return True if still open."""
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
            self._notify(format_gamma_buyer_error(pos.symbol, f"Reset {opt_bare}: empty net positions across {cnt} polls."))
            return False

        self._empty_reconcile_count[pos.symbol] = 0
        broker_qty = 0
        for row in net_rows:
            if str(row.get("exchange", "")).upper() != pos.opt_exchange.upper():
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
            self._notify(format_gamma_buyer_error(pos.symbol, f"{opt_bare} flat at broker; local state reset to IDLE."))
            return False
        if broker_qty != pos.filled_qty:
            logger.warning("%s LIVE sync %s: local=%d -> broker=%d", self._log_prefix(pos.symbol), opt_bare, pos.filled_qty, broker_qty)
            pos.filled_qty = broker_qty
            pos.lots = max(1, broker_qty // max(1, pos.lot_size))
            self.save_state()
        return True

    def _update_oi_peaks(self, quotes: Dict[str, Any]) -> None:
        for tsym, q in quotes.items():
            if not isinstance(q, dict):
                continue
            cur_oi = int(q.get("oi") or 0)
            if cur_oi <= 0:
                continue
            rec = self.state.oi_peaks.get(tsym)
            if rec is None:
                self.state.oi_peaks[tsym] = {"prev_oi": cur_oi, "peak_oi": cur_oi}
            else:
                # Preserve previous poll's OI? No: store last seen as prev_oi for NEXT poll,
                # so check_oi_unwinding should run BEFORE updating prev_oi!
                rec["prev_oi"] = cur_oi
                rec["peak_oi"] = max(int(rec.get("peak_oi") or 0), cur_oi)

    def _record_quote_snapshots(
        self,
        now_ist: datetime,
        spec: IndexGammaBuyerSpec,
        spot: float,
        expiry: date,
        watch_meta: List[Tuple[str, str, float]],
        quotes: Dict[str, Any],
    ) -> None:
        if not self.config.record_snapshots or not watch_meta:
            return
        snap_path = self.snapshot_dir / f"gamma_snapshots_{now_ist.date().isoformat()}.csv"
        try:
            snap_path.parent.mkdir(parents=True, exist_ok=True)
            write_header = not snap_path.exists() or snap_path.stat().st_size == 0
            ts_str = now_ist.isoformat(timespec="seconds")
            exp_str = expiry.isoformat()
            with snap_path.open("a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=_SNAPSHOT_COLUMNS)
                if write_header:
                    writer.writeheader()
                for tsym, opt_type, strike in watch_meta:
                    q = quotes.get(tsym) or {}
                    bid, ask, oi = extract_bid_ask_oi(q)
                    writer.writerow({
                        "timestamp": ts_str,
                        "symbol": spec.name,
                        "spot": round(spot, 2),
                        "opt_tsym": tsym,
                        "opt_type": opt_type,
                        "strike": strike,
                        "expiry": exp_str,
                        "ltp": float(q.get("last_price") or 0.0),
                        "bid": bid,
                        "ask": ask,
                        "volume": int(q.get("volume") or 0),
                        "oi": oi,
                    })
        except OSError as exc:
            logger.warning("%s Snapshot write failed at %s: %s", self._log_prefix(spec.name), snap_path, exc)

    def _execute_full_exit(
        self,
        pos: GammaBuyerPositionState,
        spec: IndexGammaBuyerSpec,
        executor: IndexGammaBuyerExecutor,
        now_ist: datetime,
        bid_px: float,
        reason: str,
    ) -> Dict[str, Any]:
        snap_tsym = pos.opt_tsym
        snap_dir = pos.direction
        snap_opt_type = pos.opt_type
        snap_entry_px = pos.entry_price
        snap_entry_time = pos.entry_time
        snap_lots = max(1, (pos.exit_filled_qty + pos.filled_qty) // max(1, pos.lot_size or spec.default_lot_size))

        res = executor.exit_long(pos, bid_px, reason, self.save_state)
        if not res.ok:
            return {"action": "EXIT_PENDING", "symbol": spec.name, "reason": reason, "error": res.error}
        if res.filled_qty <= 0:
            self.save_state()
            return {"action": "RECOVERED_EMPTY", "symbol": spec.name, "reason": reason}

        exit_px = res.fill_price
        total_qty = res.filled_qty
        costs_dict = calculate_long_option_costs(snap_entry_px, exit_px, total_qty, slippage_per_share=0.0)
        gross_pnl = float(costs_dict["gross_pnl"])
        costs = float(costs_dict["total_costs"])
        net_pnl = float(costs_dict["net_pnl"])

        pos.cooldown_until = (now_ist + timedelta(minutes=self.config.cooldown_minutes)).isoformat()
        trade_rec = {
            "date": now_ist.date().isoformat(),
            "symbol": spec.name,
            "mode": self.config.mode,
            "direction": snap_dir,
            "opt_type": snap_opt_type,
            "opt_tsym": snap_tsym,
            "quantity": total_qty,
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
        sig_prefix = "DAY_HL" if self.config.signal_mode.upper() == "DAY_HL_5M" else "GAMMA_BLAST"
        append_trade_ledger(
            {
                "date": now_ist.date().isoformat(),
                "desk": f"INDEX_{spec.name}_GAMMA_BUY",
                "mode": self.config.mode,
                "direction": snap_dir,
                "instrument": snap_tsym,
                "lots": snap_lots,
                "quantity": total_qty,
                "entry_time": snap_entry_time,
                "exit_time": now_ist.isoformat(),
                "entry_price": snap_entry_px,
                "exit_price": round(exit_px, 2),
                "why_taken": f"{sig_prefix}_{snap_dir}",
                "exit_reason": reason,
                "realized_pnl": net_pnl,
            },
            ledger_path=self.ledger_path,
        )
        self._notify(
            format_gamma_buyer_exit(
                mode=self.config.mode,
                symbol=spec.name,
                reason=reason,
                opt_tsym=snap_tsym,
                qty=total_qty,
                entry_px=snap_entry_px,
                exit_px=exit_px,
                net_pnl=net_pnl,
                costs=costs,
            )
        )
        return {"action": "EXITED", "symbol": spec.name, "reason": reason, "net_pnl": net_pnl, "costs": costs}

    def _manage_active_position(
        self,
        pos: GammaBuyerPositionState,
        spec: IndexGammaBuyerSpec,
        executor: IndexGammaBuyerExecutor,
        now_ist: datetime,
    ) -> Dict[str, Any]:
        resolved, err = executor.reconcile_unresolved_order(pos, self.save_state)
        if not resolved:
            return {"action": "WAITING_ORDER", "symbol": spec.name, "error": err}

        if pos.status == "EXITING" and pos.filled_qty == 0 and pos.exit_filled_qty > 0:
            reason = pos.pending_exit_reason or "EXIT_RECONCILED"
            return self._execute_full_exit(pos, spec, executor, now_ist, pos.exit_price, reason)

        if not self._reconcile_live_position(pos):
            return {"action": "RECONCILED_FLAT", "symbol": spec.name}

        if pos.status == "IDLE":
            return {"action": "IDLE", "symbol": spec.name}

        quotes = self._call_kite("monitor option quote", lambda: self.kite.quote([pos.opt_tsym])) or {}
        oq = quotes.get(pos.opt_tsym) or {}
        bid, _, _ = extract_bid_ask_oi(oq)
        ltp_opt = float(oq.get("last_price") or 0.0)
        mark_bid = bid if bid > 0 else ltp_opt

        if pos.status in ("ENTERING", "EXITING"):
            reason = pos.pending_exit_reason or ("CRASH_RECOVERY" if pos.status == "ENTERING" else "EXIT_RETRY")
            return self._execute_full_exit(pos, spec, executor, now_ist, mark_bid or pos.entry_price, reason)

        try:
            ltp_data = self._call_kite("monitor spot ltp", lambda: self.kite.ltp([spec.spot_symbol])) or {}
            spot_ltp = float((ltp_data.get(spec.spot_symbol) or {}).get("last_price") or 0.0)
            if spot_ltp > 0:
                pos.last_spot = spot_ltp
        except Exception as exc:
            logger.debug("%s Spot LTP fetch skipped: %s", self._log_prefix(spec.name), exc)

        if mark_bid > 0:
            pos.last_opt_bid = mark_bid
            pos.peak_price = max(pos.peak_price or pos.entry_price, mark_bid)
        pos.last_checked_at = now_ist.isoformat()

        spot_ema_broken = False
        ema_span = self.config.spot_exit_ema_span
        if ema_span > 0:
            spot_5m = self._fetch_bars(
                spec.spot_token,
                now_ist - timedelta(days=5),
                now_ist,
                "5minute",
                f"{spec.name} 5m spot exit",
            )
            spot_ema_broken, _, _ = evaluate_spot_ema_exit(
                spot_5m,
                now_ist=now_ist,
                opt_type=pos.opt_type,
                entry_bar_ts=pos.entry_bar_ts,
                ema_span=ema_span,
            )

        sq_t = time.fromisoformat(self.config.squareoff_ist)
        action, reason, exit_qty, next_armed = evaluate_gamma_exit(
            now_ist=now_ist,
            squareoff_t=sq_t,
            entry_price=pos.entry_price,
            entry_time_iso=pos.entry_time,
            cur_bid=mark_bid or pos.last_opt_bid,
            peak_price=pos.peak_price or pos.entry_price,
            trail_armed=pos.trail_armed,
            scaled_out=pos.scaled_out,
            lots=pos.lots,
            lot_size=pos.lot_size,
            filled_qty=pos.filled_qty,
            hard_sl_pct=self.config.hard_sl_pct,
            time_stop_minutes=self.config.time_stop_minutes,
            time_stop_min_gain_pct=self.config.time_stop_min_gain_pct,
            scale_out_trigger_pct=self.config.scale_out_trigger_pct,
            trail_arm_gain_pct=self.config.trail_arm_gain_pct,
            trail_drawdown_pct=self.config.trail_drawdown_pct,
            spot_ema_broken=spot_ema_broken,
            spot_exit_reason=f"SPOT_EMA{ema_span}" if ema_span > 0 else "SPOT_EMA9",
        )
        pos.trail_armed = next_armed
        self.save_state()

        if action == "SCALE_OUT":
            res = executor.exit_long(pos, mark_bid, reason, self.save_state, exit_qty=exit_qty)
            if res.ok:
                self._notify(
                    format_gamma_buyer_scale_out(
                        mode=self.config.mode,
                        symbol=spec.name,
                        opt_tsym=pos.opt_tsym,
                        sold_qty=res.filled_qty,
                        rem_qty=pos.filled_qty,
                        exit_px=res.fill_price,
                        entry_px=pos.entry_price,
                    )
                )
                return {"action": "SCALED_OUT", "symbol": spec.name, "sold_qty": res.filled_qty, "rem_qty": pos.filled_qty}
            return {"action": "SCALE_OUT_PENDING", "symbol": spec.name, "error": res.error}

        if action == "EXIT_FULL":
            return self._execute_full_exit(pos, spec, executor, now_ist, mark_bid or pos.entry_price, reason)

        return {"action": "HOLD", "symbol": spec.name, "opt_tsym": pos.opt_tsym, "bid": mark_bid}

    def _evaluate_entry(
        self,
        pos: GammaBuyerPositionState,
        spec: IndexGammaBuyerSpec,
        executor: IndexGammaBuyerExecutor,
        now_ist: datetime,
    ) -> Dict[str, Any]:
        today = now_ist.date()
        today_str = today.isoformat()
        pos.rollover_day(today_str)

        last_fail = self._last_entry_fail_at.get(spec.name)
        if last_fail is not None and 0.0 <= (now_ist - last_fail).total_seconds() < 120.0:
            return {"action": "IDLE", "symbol": spec.name, "reason": "Entry failure cooldown active"}

        scan_start_t = time.fromisoformat(self.config.scan_start_ist)
        entry_cutoff_t = time.fromisoformat(self.config.entry_cutoff_ist)
        if now_ist.time() < scan_start_t or now_ist.time() >= entry_cutoff_t:
            return {"action": "IDLE", "symbol": spec.name, "reason": "Outside gamma scan window"}

        if pos.trades_today >= self.config.max_trades_per_symbol_per_day:
            return {"action": "IDLE", "symbol": spec.name, "reason": "Max daily trades reached"}

        if pos.cooldown_until:
            try:
                if now_ist < datetime.fromisoformat(pos.cooldown_until):
                    return {"action": "IDLE", "symbol": spec.name, "reason": "Post-exit cooldown active"}
            except ValueError:
                pass

        instruments = self._get_exchange_instruments(spec.options_exchange, today)
        expiry = resolve_zero_dte_expiry(instruments, spec.option_name, today, max_dte=self.config.max_dte)
        if expiry is None:
            msg = f"No expiry within <= {self.config.max_dte} DTE on {today_str}"
            self._log_skip_gate(spec.name, today, "NOT_DTE_WINDOW", msg)
            return {"action": "IDLE", "symbol": spec.name, "reason": msg}

        ltp_data = self._call_kite("spot ltp", lambda: self.kite.ltp([spec.spot_symbol])) or {}
        spot_ltp = float((ltp_data.get(spec.spot_symbol) or {}).get("last_price") or 0.0)
        if spot_ltp <= 0:
            return {"action": "IDLE", "symbol": spec.name, "reason": "Spot LTP unavailable"}

        # Snapshot configured offsets + ATM +/- 1 CE/PE quotes to maintain OI baseline & record tick dataset
        watch_offsets = sorted(set(self.config.strike_offsets) | {-1, 0, 1})
        watch_meta: List[Tuple[str, str, float]] = []
        for opt_type in ("CE", "PE"):
            for off in watch_offsets:
                st_px = solve_strike_for_offset(spot_ltp, opt_type, spec.strike_step, offset_steps=off)
                meta = find_option_contract_meta(
                    instruments, spec.option_name, expiry, opt_type, st_px, spec.options_exchange, spec.default_lot_size
                )
                if meta is not None:
                    watch_meta.append((meta[0], opt_type, st_px))
        watch_syms = sorted({m[0] for m in watch_meta})
        watch_quotes: Dict[str, Any] = {}
        if watch_syms:
            watch_quotes = self._call_kite("watch option quotes", lambda: self.kite.quote(watch_syms)) or {}
            self._record_quote_snapshots(now_ist, spec, spot_ltp, expiry, watch_meta, watch_quotes)

        signal_mode = self.config.signal_mode.upper()
        sig_adx = 0.0
        if signal_mode == "DAY_HL_5M":
            spot_5m = self._fetch_bars(
                spec.spot_token, now_ist - timedelta(days=5), now_ist, "5minute", f"{spec.name} 5m spot"
            )
            day_sig = find_day_hl_5m_breakout(
                spot_5m,
                now_ist=now_ist,
                min_adx=self.config.min_adx,
                ema_span=max(2, self.config.spot_exit_ema_span or 9),
            )
            if day_sig is None:
                if watch_quotes:
                    self._update_oi_peaks(watch_quotes)
                return {"action": "IDLE", "symbol": spec.name, "reason": "No 5m Day-HL breakout"}
            sig_dir = day_sig.direction
            sig_opt_type = day_sig.opt_type
            sig_spot_close = day_sig.spot_close
            sig_range_pct = day_sig.day_range_pct
            sig_bar_ts = day_sig.bar_ts_iso
            sig_adx = day_sig.adx14
        else:
            spot_1m = self._fetch_1m_bars(spec.spot_token, now_ist - timedelta(days=3), now_ist, f"{spec.name} 1m spot")
            coil_pct_limit = min(spec.coil_max_range_pct, self.config.coil_max_range_pct)
            coil_sig = find_spot_coil_breakout(
                spot_1m,
                now_ist=now_ist,
                coil_bars_1m=self.config.coil_bars_1m,
                coil_max_range_pct=coil_pct_limit,
            )
            if coil_sig is None:
                if watch_quotes:
                    self._update_oi_peaks(watch_quotes)
                return {"action": "IDLE", "symbol": spec.name, "reason": "No coil breakout"}
            sig_dir = coil_sig.direction
            sig_opt_type = coil_sig.opt_type
            sig_spot_close = coil_sig.spot_close
            sig_range_pct = coil_sig.coil_range_pct
            sig_bar_ts = coil_sig.bar_ts_iso

        if pos.last_signal_bar_ts == sig_bar_ts:
            if watch_quotes:
                self._update_oi_peaks(watch_quotes)
            return {"action": "IDLE", "symbol": spec.name, "reason": f"Bar {sig_bar_ts} already evaluated"}

        chosen: Optional[GammaBlastCandidate] = None
        last_reject = "No valid strike"
        for off in self.config.strike_offsets:
            strike = solve_strike_for_offset(sig_spot_close, sig_opt_type, spec.strike_step, offset_steps=off)
            meta = find_option_contract_meta(
                instruments, spec.option_name, expiry, sig_opt_type, strike, spec.options_exchange, spec.default_lot_size
            )
            if meta is None:
                last_reject = f"Missing contract {sig_opt_type} {strike}"
                continue
            opt_tsym, opt_token, lot_size = meta
            oq = watch_quotes.get(opt_tsym)
            if oq is None:
                extra_q = self._call_kite("candidate quote", lambda: self.kite.quote([opt_tsym])) or {}
                oq = extra_q.get(opt_tsym) or {}
                watch_quotes.update(extra_q)

            q_ok, q_reason, bid, ask, cur_oi = validate_gamma_contract_quote(
                oq,
                min_premium=spec.min_premium,
                max_premium=spec.max_premium,
                max_spread_pct=self.config.max_spread_pct,
                min_oi=self.config.min_oi,
            )
            if not q_ok:
                last_reject = f"{opt_tsym}: {q_reason}"
                continue

            vol_ratio = 1.0
            if self.config.vol_surge_mult > 0:
                opt_1m = self._fetch_1m_bars(opt_token, now_ist - timedelta(hours=6), now_ist, f"{opt_tsym} 1m")
                vol_ok, latest_vol, med_vol, vol_ratio = check_option_volume_surge(
                    opt_1m, now_ist=now_ist, lookback_bars=20, surge_mult=self.config.vol_surge_mult
                )
                if not vol_ok:
                    last_reject = f"{opt_tsym}: Vol {vol_ratio:.2f}x < {self.config.vol_surge_mult:.1f}x ({int(latest_vol)}/{int(med_vol)})"
                    continue

            oi_rec = self.state.oi_peaks.get(opt_tsym) or {}
            oi_ok, oi_reason = check_oi_unwinding(
                cur_oi=cur_oi,
                prev_oi=int(oi_rec.get("prev_oi") or 0),
                peak_oi=int(oi_rec.get("peak_oi") or 0),
                require_oi_unwind=self.config.require_oi_unwind,
            )
            if not oi_ok:
                last_reject = f"{opt_tsym}: {oi_reason}"
                continue

            chosen = GammaBlastCandidate(
                symbol=spec.name,
                direction=sig_dir,
                opt_type=sig_opt_type,
                opt_tsym=opt_tsym,
                opt_exchange=spec.options_exchange,
                opt_token=opt_token,
                strike=strike,
                opt_expiry=expiry,
                lot_size=lot_size,
                dte_cal=(expiry - today).days,
                bid=bid,
                ask=ask,
                oi=cur_oi,
                spot=sig_spot_close,
                coil_range_pct=sig_range_pct,
                vol_ratio=vol_ratio,
                signal_bar_ts=sig_bar_ts,
                adx14=sig_adx,
                signal_mode=signal_mode,
            )
            break

        if watch_quotes:
            self._update_oi_peaks(watch_quotes)

        if chosen is None:
            pos.last_signal_bar_ts = sig_bar_ts
            self.save_state()
            self._log_skip_gate(spec.name, today, "SKIPPED_BLAST_FILTER", last_reject)
            return {"action": "SKIPPED_FILTER", "symbol": spec.name, "reason": last_reject}

        pos.mode = self.config.mode
        pos.trade_date = today_str
        pos.entry_time = now_ist.isoformat()
        pos.entry_spot = sig_spot_close
        pos.entry_bar_ts = sig_bar_ts
        pos.last_signal_bar_ts = sig_bar_ts
        pos.scaled_out = False
        pos.trail_armed = False

        ent = executor.enter_long(pos, chosen, lots=self.config.lots, desk_state_saver=self.save_state)
        if not ent.ok:
            self._last_entry_fail_at[spec.name] = now_ist
            self._notify(format_gamma_buyer_error(spec.name, f"Entry failed ({chosen.opt_tsym}): {ent.error}"))
            return {"action": "ENTRY_FAILED", "symbol": spec.name, "error": ent.error}

        pos.trades_today += 1
        self._last_entry_fail_at.pop(spec.name, None)
        self._last_skip_log_key.pop(spec.name, None)
        self.save_state()

        self._notify(
            format_gamma_buyer_entry(
                mode=self.config.mode,
                symbol=spec.name,
                direction=chosen.direction,
                opt_tsym=chosen.opt_tsym,
                qty=ent.filled_qty,
                lots=pos.lots,
                fill_px=ent.fill_price,
                hard_sl_px=round(ent.fill_price * (1.0 - self.config.hard_sl_pct), 2),
                spot=chosen.spot,
                vol_ratio=chosen.vol_ratio,
                coil_range_pct=chosen.coil_range_pct,
                signal_mode=chosen.signal_mode,
                adx14=chosen.adx14,
            )
        )
        return {
            "action": "ENTERED",
            "symbol": spec.name,
            "direction": chosen.direction,
            "opt_tsym": chosen.opt_tsym,
            "fill_price": ent.fill_price,
            "qty": ent.filled_qty,
            "vol_ratio": round(chosen.vol_ratio, 2),
            "adx14": round(chosen.adx14, 1),
        }

    def step(self, now_ist: Optional[datetime] = None) -> Dict[str, Any]:
        """Execute one deterministic poll step across configured index symbols."""
        cur = now_ist or datetime.now(_IST).replace(tzinfo=None)
        if cur.tzinfo is not None:
            cur = cur.astimezone(_IST).replace(tzinfo=None)

        is_open, session_reason = is_market_open(now=cur, ignore_holidays=self.config.ignore_holidays)
        if not is_open:
            logger.debug("%s Session closed (%s).", self._log_prefix(), session_reason)
            return {"action": "SESSION_CLOSED", "reason": session_reason}

        results: Dict[str, Any] = {}
        try:
            for sym in self.config.symbols:
                spec = self.specs[sym]
                executor = self.executors[sym]
                pos = self.state.get_position(sym, spec.default_lot_size, spec.options_exchange, self.config.mode)
                if pos.status != "IDLE":
                    results[sym] = self._manage_active_position(pos, spec, executor, cur)
                else:
                    results[sym] = self._evaluate_entry(pos, spec, executor, cur)
            return {"action": "OK", "results": results}
        except (
            OSError,
            KeyError,
            TypeError,
            ValueError,
            AttributeError,
            RuntimeError,
            KiteException,
            requests.RequestException,
        ) as exc:
            logger.exception("%s Desk step error: %s", self._log_prefix(), exc)
            self._notify(format_gamma_buyer_error("ALL", str(exc)))
            return {"action": "ERROR", "error": str(exc), "results": results}


__all__ = ["IndexGammaBuyerDesk", "IndexQuoteFeed"]
