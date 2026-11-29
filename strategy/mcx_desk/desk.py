"""Orchestrator for the MCX Directional Option-Selling Desk."""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from zoneinfo import ZoneInfo

from strategy.holidays import is_mcx_trading_holiday
from strategy.ledger import append_trade_ledger
from notifications.telegram import TelegramNotifier
from strategy.mcx_desk.calendar_events import EventBlackoutEngine, load_events
from strategy.mcx_desk.config import McxDeskConfig
from strategy.mcx_desk.consensus import ConsensusEngine, log_verdict_csv
from strategy.mcx_desk.execution import McxExecutor, SpreadChoice, select_spread_legs
from strategy.mcx_desk.iv_store import IvStore
from strategy.mcx_desk.llm_gateway import LlmGateway
from strategy.mcx_desk.market_data import (
    CandleBuilder,
    ChainSnapshotter,
    InstrumentCache,
    back_adjust_daily_continuous,
)
from strategy.mcx_desk.models import McxPosition
from strategy.mcx_desk.news_fetcher import NewsFetcher
from strategy.mcx_desk.reconcile import reconcile_positions
from strategy.mcx_desk.risk import RiskManager, RiskState
from strategy.mcx_desk.session import SessionInfo, next_mcx_open, session_for
from strategy.mcx_desk.specs import CommoditySpec, load_specs
from strategy.mcx_desk.technical_gateway import TechnicalGateway, TechnicalSnapshot
from strategy.mcx_desk.watchdog import is_killswitch_active, write_heartbeat

logger = logging.getLogger("strategy.mcx_desk.desk")
IST = ZoneInfo("Asia/Kolkata")


class McxDirectionalDesk:
    def __init__(
        self,
        cfg: McxDeskConfig,
        paper_mode: bool = True,
        kite: Any = None,
        state_path: Optional[str | Path] = None,
        killswitch_path: Optional[str | Path] = None,
        clock: Optional[Callable[[], datetime]] = None,
        order_manager: Optional[Any] = None,
    ) -> None:
        self.cfg = cfg
        self.paper_mode = paper_mode
        self.kite = kite
        self.clock = clock or (lambda: datetime.now(IST))
        self.state_path = Path(state_path or (cfg.paper_state_file if paper_mode else cfg.live_state_file))
        self.killswitch_path = Path(killswitch_path or cfg.killswitch_file)
        self.notifier = TelegramNotifier()
        self._llm_key_alert_sent = False

        # Components
        self.session_fn = session_for
        self.events = load_events(cfg.macro_events_file)
        self.blackout = EventBlackoutEngine(self.events, self.session_fn)
        self.iv_store = IvStore(cfg.iv_history_file, cfg.min_iv_history_sessions)
        self.news_fetcher = NewsFetcher()
        self.llm = LlmGateway(
            api_key=cfg.gemini_api_key,
            model=cfg.gemini_model,
            cache_ttl_seconds=cfg.llm_cache_ttl_seconds,
            max_calls_per_day=cfg.max_llm_calls_per_day,
        )
        self.technical = TechnicalGateway(
            adx_min_neutral=18.0,
            adx_intraday=20.0,
            adx_positional=22.0,
        )
        self.consensus = ConsensusEngine(
            min_tech_confidence=cfg.min_tech_confidence,
            min_llm_conviction=cfg.min_llm_conviction,
            llm_can_downgrade_horizon=cfg.llm_can_downgrade_horizon,
        )
        self.risk = RiskManager(cfg)
        self.instruments = InstrumentCache(kite)
        self.chain_snapshotter = ChainSnapshotter(kite)
        self.candle_builder = CandleBuilder()
        om = order_manager
        if om is None and not paper_mode and kite is not None:
            from strategy.mcx_desk.order_manager import McxOrderManager

            om = McxOrderManager(kite)
        self.executor = McxExecutor(
            order_manager=om,
            paper_mode=paper_mode,
            allow_protected_market_exit=cfg.allow_protected_market_exit,
        )

        self.positions: List[McxPosition] = []
        self.risk_state = RiskState(
            session_date=self.clock().date().isoformat(),
            week_start=(self.clock().date() - timedelta(days=self.clock().date().weekday())).isoformat(),
        )
        self.specs: Dict[str, CommoditySpec] = {}
        self._loaded_date: Optional[Any] = None
        self._last_reconcile_ts: float = 0.0
        self._last_evaluated_bar: Dict[str, datetime] = {}
        self._load_state()

    def _load_state(self) -> None:
        if not self.state_path.exists():
            return
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.positions = [McxPosition.from_dict(p) for p in raw.get("positions", [])]
            if "risk_state" in raw:
                self.risk_state = RiskState.from_dict(raw["risk_state"])
        except Exception as e:
            logger.critical("🚨 Corrupt state file at %s: %s. Halting startup to prevent trading empty with open positions!", self.state_path, e)
            if hasattr(self, "notifier") and self.notifier:
                try:
                    self.notifier.send_message(f"🚨 <b>[MCX CRITICAL] Corrupt state file {self.state_path}:</b> {e}")
                except Exception:
                    pass
            raise RuntimeError(f"Corrupt MCX state file {self.state_path}: {e}") from e

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        payload = {
            "schema_version": 1,
            "positions": [p.to_dict() for p in self.positions],
            "risk_state": self.risk_state.to_dict(),
        }
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def _refresh_instruments_and_specs(self, today: Any) -> None:
        if self._loaded_date == today:
            return
        try:
            instruments = self.instruments.refresh(today)
            if instruments:
                self.specs = load_specs(instruments, self.cfg.watchlist)
                logger.info("Refreshed specs for %d commodities on watchlist.", len(self.specs))
            self._loaded_date = today
        except Exception as e:
            logger.error("Error refreshing instruments/specs for date %s: %s", today, e, exc_info=True)

    def _monitor_open_positions(self, now: datetime, sess: SessionInfo) -> int:
        open_positions = [p for p in self.positions if p.status == "OPEN"]
        if not open_positions:
            return 0

        # Batch-fetch live quotes for all open positions in ONE single Kite API call
        batch_quotes: Dict[str, dict] = {}
        if self.kite is not None:
            all_symbols = set()
            for p in open_positions:
                all_symbols.add(f"MCX:{p.short_leg.tradingsymbol}")
                if p.hedge_leg is not None:
                    all_symbols.add(f"MCX:{p.hedge_leg.tradingsymbol}")
            if all_symbols:
                try:
                    raw_q = self.kite.quote(list(all_symbols))
                    for k, v in raw_q.items():
                        clean_sym = k.split(":")[-1]
                        depth = v.get("depth", {})
                        buys = depth.get("buy", [])
                        sells = depth.get("sell", [])
                        batch_quotes[clean_sym] = {
                            "bid": float(buys[0]["price"]) if buys and buys[0].get("price", 0) > 0 else float(v.get("last_price", 0)),
                            "ask": float(sells[0]["price"]) if sells and sells[0].get("price", 0) > 0 else float(v.get("last_price", 0)),
                            "last_price": float(v.get("last_price", 0)),
                        }
                except Exception as qe:
                    logger.warning("Failed to batch-fetch live quotes for open positions: %s", qe)

        for pos in open_positions:
            try:
                blackout_flatten, b_reason = self.blackout.should_flatten_before_event(pos.symbol, now)
                s_sym = pos.short_leg.tradingsymbol
                quotes = dict(batch_quotes)

                # Fallback quotes for paper testing if no live quotes available
                if s_sym not in quotes:
                    quotes[s_sym] = {"bid": pos.short_leg.entry_price_pts, "ask": pos.short_leg.entry_price_pts, "last_price": pos.short_leg.entry_price_pts}
                if pos.hedge_leg is not None and pos.hedge_leg.tradingsymbol not in quotes:
                    quotes[pos.hedge_leg.tradingsymbol] = {
                        "bid": pos.hedge_leg.entry_price_pts,
                        "ask": pos.hedge_leg.entry_price_pts,
                        "last_price": pos.hedge_leg.entry_price_pts,
                    }

                # 2. Compute completed 5m bar close if available
                completed_5m_close = None
                if pos.short_leg.instrument_token:
                    bars_5m = self.candle_builder.bars(pos.short_leg.instrument_token, "5m", now)
                    if not bars_5m.empty:
                        completed_5m_close = float(bars_5m["close"].iloc[-1])

                try:
                    exp_date = datetime.strptime(pos.expiry_date, "%Y-%m-%d").date()
                    dte = max(0, (exp_date - now.date()).days)
                except Exception:
                    dte = 1

                # 3. Evaluate exit rules
                exit_dec = self.risk.evaluate_exit(
                    pos=pos,
                    quotes=quotes,
                    completed_5m_close=completed_5m_close,
                    dte=dte,
                    session=sess,
                    now_ist=now,
                    blackout_flatten=blackout_flatten,
                )

                if exit_dec is not None:
                    logger.info("Exit triggered for %s (%s): %s", pos.position_id, pos.symbol, exit_dec.reason)
                    self.executor.exit_position(pos, quotes, exit_dec.reason, now)
                    self.risk_state.record_trade_exit(pos.realized_pnl_inr)
                    if "STOP" in exit_dec.reason:
                        self.risk_state.record_stop_out(pos.symbol, now, pos.direction)
                    self._save_state()

                    # Telegram alert
                    try:
                        pnl_emoji = "🟢" if pos.realized_pnl_inr >= 0 else "🔴"
                        self.notifier.send_message(
                            f"{pnl_emoji} <b>[MCX Position Exited]</b>\n"
                            f"<b>{pos.symbol}</b> {pos.direction} ({pos.horizon})\n"
                            f"Exit Reason: <code>{exit_dec.reason}</code>\n"
                            f"Realized PnL: <b>₹{pos.realized_pnl_inr:,.2f}</b> (Gross: ₹{pos.gross_pnl_inr:,.2f})\n"
                            f"Net Credit: ₹{pos.net_credit_pts:.2f}"
                        )
                    except Exception as te:
                        logger.warning("Failed to send exit alert: %s", te)

            except Exception as pe:
                logger.exception("Error monitoring open position %s: %s", pos.position_id, pe)

        return len([p for p in self.positions if p.status == "OPEN"])

    def _reconcile_broker_positions(self, now: datetime) -> None:
        if self.paper_mode or self.kite is None:
            return
        now_ts = now.timestamp()
        if (now_ts - self._last_reconcile_ts) < 60.0:
            return
        self._last_reconcile_ts = now_ts
        try:
            net_positions = self.kite.positions().get("net", [])
            res = reconcile_positions(self.positions, net_positions)
            if not res.ok:
                logger.critical("Broker reconciliation discrepancy detected: %s", res.issues)
                self.notifier.send_message(
                    f"🚨 <b>[MCX Reconciliation Mismatch]</b>:\n"
                    f"<code>{', '.join(res.issues)}</code>\n"
                    "Please verify broker terminal immediately!"
                )
                if res.halt_entries:
                    self.risk_state.halted_reason = f"RECONCILE_DISCREPANCY:{','.join(res.issues)}"
                    self._save_state()
            else:
                logger.debug("Broker reconciliation passed.")
        except Exception as e:
            logger.exception("Error executing broker position reconciliation: %s", e)

    def _evaluate_entries(self, now: datetime, sess: SessionInfo) -> None:
        if self.risk_state.halted_reason:
            logger.debug("Entries halted: %s", self.risk_state.halted_reason)
            return

        open_symbols = {p.symbol for p in self.positions if p.status == "OPEN"}

        for sym in self.cfg.watchlist:
            if sym in open_symbols:
                continue
            if sym not in self.specs:
                continue
            spec = self.specs[sym]

            try:
                blackout_active, _ = self.blackout.is_entry_blocked(sym, now)
                # Check liquid entry time window (e.g. 17:00 to 22:00 IST)
                sh, sm = (int(x) for x in spec.entry_start_ist.split(":"))
                eh, em = (int(x) for x in spec.entry_end_ist.split(":"))
                now_t = now.time()
                if not (now_t >= time(sh, sm) and now_t <= time(eh, em)):
                    continue

                # Check portfolio risk limits
                allowed, risk_reason = self.risk.can_enter(
                    symbol=sym,
                    horizon="INTRADAY",
                    dte=5,
                    now_ist=now,
                    open_positions=self.positions,
                    state=self.risk_state,
                    proposed_max_loss_inr=self.cfg.per_trade_max_loss,
                    spec=spec,
                    blackout_active=blackout_active,
                )
                if not allowed:
                    logger.debug("Entry for %s blocked by risk rule: %s", sym, risk_reason)
                    continue

                # Completed bars check
                fut_info = self.instruments.resolve_underlying(sym, now.date())
                if not fut_info:
                    continue
                token = fut_info.get("instrument_token")
                if not token:
                    continue

                bars_15m = self.candle_builder.bars(token, "15m", now)
                bars_1h = self.candle_builder.bars(token, "1h", now)
                if bars_15m.empty or len(bars_15m) < 20:
                    continue

                last_bar_end = bars_15m["bar_end"].iloc[-1]
                if self._last_evaluated_bar.get(sym) == last_bar_end:
                    continue  # Already evaluated on this completed 15m candle; do not re-scan until next bar closes

                # Technical evaluation
                tech_verdict, tech_feat = self.technical.evaluate(sym, spec.bucket, bars_15m, bars_1h, now)
                if tech_verdict.direction == "NEUTRAL":
                    self._last_evaluated_bar[sym] = last_bar_end
                    continue

                # Pre-Gate 1: Minimum technical confidence threshold
                if tech_verdict.confidence < self.cfg.min_tech_confidence:
                    logger.debug("Technical confidence %.2f below threshold %.2f for %s; skipping LLM call", tech_verdict.confidence, self.cfg.min_tech_confidence, sym)
                    self._last_evaluated_bar[sym] = last_bar_end
                    continue

                # Pre-Gate 2: Expiry resolution
                expiries = self.instruments.tradable_expiries(sym, now.date())
                if not expiries:
                    self._last_evaluated_bar[sym] = last_bar_end
                    continue
                target_expiry = expiries[0]
                dte = max(1, (target_expiry - now.date()).days)

                # Pre-Gate 3: IV/RV filter check (blocks LLM if market IV percentile is low)
                iv_ok, iv_reason, iv_pct = self.iv_store.check_iv_filter(
                    sym,
                    dte,
                    min_iv_percentile=self.cfg.min_iv_percentile,
                    min_iv_rv_ratio=self.cfg.min_iv_rv_ratio,
                )
                if not iv_ok:
                    logger.debug("IV filter rejected %s (%s); skipping LLM call", sym, iv_reason)
                    self._last_evaluated_bar[sym] = last_bar_end
                    continue

                # Pre-Gate 4: Event blackout check (blocks LLM if macro event is impending)
                if blackout_active:
                    logger.debug("Event blackout active for %s; skipping LLM call", sym)
                    self._last_evaluated_bar[sym] = last_bar_end
                    continue

                # ALL PRE-GATES PASSED: Fetch sanitized headlines (cached) and query LLM Gateway
                headlines = self.news_fetcher.fetch_headlines(sym, now, limit=6)
                ltp = float(bars_15m["close"].iloc[-1])
                atr = float(tech_feat.adx_value) if tech_feat else 20.0
                ctx = {"ltp": ltp, "atr_15m": atr, "dte": dte}

                llm_verdict = self.llm.evaluate(
                    symbol=sym,
                    tech_direction=tech_verdict.direction,
                    context=ctx,
                    headlines=headlines,
                    now_ist=now,
                )
                self._last_evaluated_bar[sym] = last_bar_end

                # Evaluate Consensus
                signal, reject_reason = self.consensus.evaluate(
                    symbol=sym,
                    bucket=spec.bucket,
                    tech=tech_verdict,
                    llm=llm_verdict,
                    now=now,
                    blackout_active=blackout_active,
                    iv_ok=iv_ok,
                )

                # Log verdict to CSV
                log_verdict_csv(
                    path=self.cfg.verdict_log_file,
                    evaluation_id=tech_verdict.evaluation_id,
                    symbol=sym,
                    tech=tech_verdict,
                    llm=llm_verdict,
                    status="CONSENSUS_PASSED" if signal else "REJECTED",
                    reason="OK" if signal else reject_reason,
                    futures_price=ltp,
                    atr=atr,
                    iv_percentile=iv_pct,
                    iv_mode="IV_PERCENTILE" if self.iv_store.history_sessions_count(sym) >= self.cfg.min_iv_history_sessions else "DAY_ONE_IV_RV",
                    blackout=blackout_active,
                )

                if signal is None:
                    continue

                # Snapshot chain and find spread legs
                opt_rows = self.instruments.options_for_expiry(sym, target_expiry)
                chain = self.chain_snapshotter.snapshot(opt_rows)
                choice = select_spread_legs(
                    chain=chain,
                    signal=signal,
                    futures_price=ltp,
                    dte=dte,
                    iv=0.30,
                    atr_daily=atr * 2.0,
                    spec=spec,
                    cfg=self.cfg,
                )
                if not isinstance(choice, SpreadChoice):
                    logger.debug("Spread selection skipped for %s: %s", sym, choice.detail)
                    continue

                lots = self.risk.calculate_lots(
                    spec=spec,
                    stop_loss_pts=choice.credit_pts * (2.0 if signal.horizon == "INTRADAY" else 2.5),
                    max_loss_pts=max(0.0, choice.width_pts - choice.credit_pts),
                    paper_mode=self.paper_mode,
                )
                if lots <= 0:
                    logger.debug("Sizing rejected %s: 0 lots fit risk limit", sym)
                    continue

                inval_level = ltp - (atr * 1.5) if signal.direction == "BULLISH" else ltp + (atr * 1.5)
                pos = self.executor.enter_position(
                    signal=signal,
                    choice=choice,
                    lots=lots,
                    spec=spec,
                    underlying_future=fut_info.get("tradingsymbol", sym),
                    expiry_date=target_expiry.isoformat(),
                    invalidation_level_pts=inval_level,
                    now_ist=now,
                )
                if pos is not None:
                    self.positions.append(pos)
                    self.risk_state.trades_today += 1
                    self._save_state()
                    logger.info("Entered new position %s for %s (%s)", pos.position_id, sym, signal.direction)

                    # Send Telegram entry alert
                    try:
                        self.notifier.send_message(
                            f"🚀 <b>[MCX Spread Entered]</b>\n"
                            f"<b>{pos.symbol}</b> {pos.direction} ({pos.horizon})\n"
                            f"Lots: <b>{lots}</b> ({pos.short_leg.quantity} qty)\n"
                            f"Short: <code>{pos.short_leg.tradingsymbol}</code> @ ₹{pos.short_leg.entry_price_pts:.2f}\n"
                            f"Hedge: <code>{pos.hedge_leg.tradingsymbol if pos.hedge_leg else 'None'}</code> @ ₹{pos.hedge_leg.entry_price_pts if pos.hedge_leg else 0.0:.2f}\n"
                            f"Net Credit: <b>₹{pos.net_credit_pts:.2f}</b> | Stop: ₹{pos.stop_cost_pts:.2f}"
                        )
                    except Exception as te:
                        logger.warning("Failed to send entry alert: %s", te)

            except Exception as se:
                logger.exception("Error evaluating entry for %s: %s", sym, se)

    def _is_market_open(self, now_ist: datetime) -> bool:
        holiday, _ = is_mcx_trading_holiday(now_ist.date())
        if holiday:
            return False
        sess: SessionInfo = self.session_fn(now_ist.date())
        return sess.open <= now_ist.time() <= sess.close

    def run_once(self, now_ist: Optional[datetime] = None) -> Dict[str, Any]:
        now = now_ist or self.clock()

        # Check market open FIRST. If off-market, skip all trading/API checks immediately.
        if not self._is_market_open(now):
            next_open = next_mcx_open(now)
            return {
                "status": "OFF_MARKET",
                "time": now.isoformat(),
                "next_open": next_open.isoformat(),
            }

        self.risk_state.roll_if_needed(now)

        # 1. Check Gemini API key health once when market is open
        if not self._llm_key_alert_sent:
            if not self.cfg.gemini_api_key:
                self.notifier.send_message(
                    "⚠️ <b>[MCX Desk Warning]</b>: <code>GEMINI_API_KEY</code> is missing in .env! "
                    "LLM Gateway is running in fail-safe mode (NEUTRAL). No trades will be taken."
                )
                self._llm_key_alert_sent = True
            elif not self.llm.health_check():
                self.notifier.send_message(
                    f"⚠️ <b>[MCX Desk Warning]</b>: Gemini API key check failed for model <code>{self.cfg.gemini_model}</code>. "
                    "Please verify your GEMINI_API_KEY. LLM Gateway will default to NEUTRAL."
                )
                self._llm_key_alert_sent = True
            else:
                self._llm_key_alert_sent = True

        if is_killswitch_active(self.killswitch_path):
            logger.critical("Killswitch active at %s! Skipping run.", self.killswitch_path)
            self.notifier.send_message(
                f"🚨 <b>[MCX Desk HALT]</b>: Killswitch is ACTIVE at <code>{self.killswitch_path}</code>. Desk paused!"
            )
            return {"status": "KILLSWITCH_ACTIVE", "time": now.isoformat()}

        sess: SessionInfo = self.session_fn(now.date())
        self._refresh_instruments_and_specs(now.date())
        self._monitor_open_positions(now, sess)
        self._reconcile_broker_positions(now)
        self._evaluate_entries(now, sess)
        write_heartbeat(self.cfg.heartbeat_file, now, "monitor", len([p for p in self.positions if p.status == "OPEN"]))

        return {"status": "OK", "time": now.isoformat(), "open_positions": len([p for p in self.positions if p.status == "OPEN"])}
