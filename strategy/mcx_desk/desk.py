"""Orchestrator for the MCX Directional Option-Selling Desk."""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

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
from strategy.mcx_desk.pricing import solve_implied_vol
from strategy.mcx_desk.reconcile import reconcile_positions
from strategy.mcx_desk.risk import RiskManager, RiskState
from strategy.mcx_desk.session import SessionInfo, next_mcx_open, session_for
from strategy.mcx_desk.specs import CommoditySpec, load_specs
from strategy.mcx_desk.technical_gateway import TechnicalGateway, TechnicalSnapshot, atr_from_bars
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

    # ------------------------------------------------------------------ market data
    def _historical_bars(self, token: Any, interval: str, now_ist: datetime, lookback_days: int) -> pd.DataFrame:
        """
        Completed OHLCV bars from Kite historical data.

        CandleBuilder is tick-driven and nothing in this repo feeds it a tick, so
        candle_builder.bars() was always empty and the desk could never satisfy the
        "len(bars_15m) < 20" entry gate. Historical data is the reliable completed-bar source.
        """
        empty = pd.DataFrame(columns=["date", "bar_end", "open", "high", "low", "close", "volume"])
        if self.kite is None or not token:
            return empty
        kite_interval = {"5m": "5minute", "15m": "15minute", "1h": "60minute", "1d": "day"}[interval]
        minutes = {"5m": 5, "15m": 15, "1h": 60}.get(interval)
        try:
            rows = self.kite.historical_data(
                int(token), now_ist - timedelta(days=lookback_days), now_ist, kite_interval
            )
        except Exception as e:
            logger.warning("Historical %s bars failed for token %s: %s", interval, token, e)
            return empty
        if not rows:
            return empty
        df = pd.DataFrame(rows)
        if "date" not in df.columns:
            return empty
        ts = pd.to_datetime(df["date"])
        if getattr(ts.dt, "tz", None) is None:
            ts = ts.dt.tz_localize(IST)
        else:
            ts = ts.dt.tz_convert(IST)
        df["date"] = ts
        if interval == "1d":
            df["bar_end"] = df["date"] + pd.Timedelta(days=1)
        else:
            df["bar_end"] = df["date"] + pd.Timedelta(minutes=minutes)
        df = df[df["bar_end"] <= now_ist].sort_values("date").reset_index(drop=True)
        for col in ("open", "high", "low", "close", "volume"):
            if col not in df.columns:
                df[col] = 0.0
        return df

    def _completed_bars(self, token: Any, interval: str, now_ist: datetime) -> pd.DataFrame:
        """Completed bars for one interval, preferring live-built bars when enough exist."""
        need = {"5m": 25, "15m": 20, "1h": 20}.get(interval, 20)
        built = self.candle_builder.bars(token, interval, now_ist)
        if not built.empty and len(built) >= need:
            return built
        lookback = {"5m": 7, "15m": 20, "1h": 60}.get(interval, 30)
        return self._historical_bars(token, interval, now_ist, lookback)

    def _atm_iv(self, sym: str, target_expiry: Any, futures_ltp: float, dte: int) -> float:
        """Cheap ATM implied-vol probe (one quote) for the IV/RV gate."""
        if self.kite is None or futures_ltp <= 0:
            return 0.0
        rows = [
            r for r in self.instruments.options_for_expiry(sym, target_expiry)
            if r.get("instrument_type") == "CE"
        ]
        if not rows:
            return 0.0
        atm = min(rows, key=lambda r: abs(float(r.get("strike") or 0) - futures_ltp))
        key = f"MCX:{atm['tradingsymbol']}"
        try:
            raw = self.kite.quote([key])
        except Exception as e:
            logger.warning("ATM IV probe failed for %s: %s", sym, e)
            return 0.0
        quote = (raw or {}).get(key) or {}
        depth = quote.get("depth") or {}
        buys = depth.get("buy") or []
        sells = depth.get("sell") or []
        bid = float(buys[0]["price"]) if buys and buys[0].get("price", 0) > 0 else 0.0
        ask = float(sells[0]["price"]) if sells and sells[0].get("price", 0) > 0 else 0.0
        mid = 0.5 * (bid + ask) if (bid > 0 and ask > 0) else float(quote.get("last_price") or 0.0)
        if mid <= 0:
            return 0.0
        iv = solve_implied_vol(
            mid,
            futures_ltp,
            float(atm.get("strike") or 0),
            max(dte, 1) / 365.0,
            "CE",
            tick_size=float(atm.get("tick_size") or 0.05),
        )
        return float(iv) if iv else 0.0

    @staticmethod
    def _realized_vol(bars_1d: pd.DataFrame, sessions: int = 20) -> float:
        """Annualised realised volatility from daily closes."""
        if bars_1d is None or bars_1d.empty or "close" not in bars_1d.columns:
            return 0.0
        closes = bars_1d["close"].astype(float).tail(sessions + 1)
        if len(closes) < 5:
            return 0.0
        returns = np.log(closes / closes.shift(1)).dropna()
        if returns.empty:
            return 0.0
        return float(returns.std(ddof=1) * np.sqrt(252.0))

    def _alert_missing_quote(self, tradingsymbol: str, now: datetime) -> None:
        """Send at most one missing-quote alert per symbol per 5 minutes."""
        if not hasattr(self, "_missing_quote_alerts"):
            self._missing_quote_alerts: Dict[str, datetime] = {}
        last = self._missing_quote_alerts.get(tradingsymbol)
        if last is not None and (now - last).total_seconds() < 300:
            return
        self._missing_quote_alerts[tradingsymbol] = now
        try:
            self.notifier.send_message(
                f"🚨 <b>[MCX NO QUOTE]</b> <code>{tradingsymbol}</code>\n"
                f"No live quote/depth available. The stop cannot be evaluated until quotes return."
            )
        except Exception:
            pass

    def _broker_leg_quantity(self, tradingsymbol: str) -> Optional[int]:
        """
        Net broker quantity for one MCX leg.
        Returns 0 when the leg is absent from the book (flat) and None when the position
        book could not be read. Callers must never act on None.
        """
        if self.paper_mode or self.kite is None:
            return None
        try:
            net = self.kite.positions().get("net", [])
        except Exception as e:
            logger.warning("Could not read broker positions for %s: %s", tradingsymbol, e)
            return None
        for p in net:
            if p.get("exchange") == "MCX" and p.get("tradingsymbol") == tradingsymbol:
                return int(p.get("quantity") or 0)
        return 0

    def _monitor_open_positions(self, now: datetime, sess: SessionInfo) -> int:
        # EXIT_FAILED positions MUST stay in the monitored set: they are still live at the
        # broker. Previously only "OPEN" was monitored, so a failed exit was abandoned with a
        # naked short and ₹0 booked P&L (which also disabled the daily loss limit).
        open_positions = [p for p in self.positions if p.status in ("OPEN", "EXIT_FAILED")]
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

                # Fallback quotes for paper testing if no live quotes available.
                # In LIVE mode we must never substitute the entry price: doing so makes the
                # stop mathematically unreachable (close_cost == entry credit) exactly when a
                # quote outage would otherwise trip it. Refuse to price instead.
                if s_sym not in quotes:
                    if self.paper_mode:
                        quotes[s_sym] = {"bid": pos.short_leg.entry_price_pts, "ask": pos.short_leg.entry_price_pts, "last_price": pos.short_leg.entry_price_pts}
                    else:
                        logger.critical(
                            "No live quote for short leg %s; refusing to fabricate a price. "
                            "Position stays open and is re-polled.",
                            s_sym,
                        )
                        self._alert_missing_quote(s_sym, now)
                        continue
                if pos.hedge_leg is not None and pos.hedge_leg.tradingsymbol not in quotes:
                    if self.paper_mode:
                        quotes[pos.hedge_leg.tradingsymbol] = {
                            "bid": pos.hedge_leg.entry_price_pts,
                            "ask": pos.hedge_leg.entry_price_pts,
                            "last_price": pos.hedge_leg.entry_price_pts,
                        }
                    else:
                        logger.critical(
                            "No live quote for hedge leg %s; refusing to fabricate a price. "
                            "Position stays open and is re-polled.",
                            pos.hedge_leg.tradingsymbol,
                        )
                        self._alert_missing_quote(pos.hedge_leg.tradingsymbol, now)
                        continue

                # A previous exit attempt failed. Reconcile with the broker BEFORE retrying:
                # if the short is already flat, re-sending the BUY-back would open a NEW long.
                if pos.status == "EXIT_FAILED":
                    short_qty_now = self._broker_leg_quantity(s_sym)
                    if short_qty_now is None:
                        logger.critical(
                            "Cannot verify whether EXIT_FAILED position %s (%s) is flat; "
                            "refusing to retry the exit blind.",
                            pos.position_id, s_sym,
                        )
                        continue
                    if short_qty_now == 0:
                        pos.status = "CLOSED"
                        pos.exit_time = now.strftime("%H:%M:%S")
                        pos.exit_reason = f"{pos.exit_reason or 'EXIT'}:VERIFIED_FLAT"
                        self.risk_state.record_trade_exit(pos.realized_pnl_inr)
                        self._save_state()
                        logger.critical(
                            "EXIT_FAILED position %s (%s) is verified FLAT at the broker. Marked CLOSED; "
                            "realized P&L cannot be recovered automatically and needs manual reconciliation.",
                            pos.position_id, pos.symbol,
                        )
                        try:
                            self.notifier.send_message(
                                f"✅ <b>[MCX EXIT VERIFIED]</b>\n<b>{pos.symbol}</b> {pos.direction} is flat at the broker.\n"
                                f"Exit reason: <code>{pos.exit_reason}</code>\n"
                                f"<b>Reconcile the actual P&amp;L from the contract note</b> (local PnL was not recoverable)."
                            )
                        except Exception:
                            pass
                        continue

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
                    if pos.status != "CLOSED":
                        # The exit did NOT complete. Do not book a trade, do not clear the
                        # position: it is still live at the broker and is retried next tick.
                        logger.critical(
                            "🚨 Exit for %s (%s) did not complete (status=%s). Position remains live; retrying.",
                            pos.position_id, pos.symbol, pos.status,
                        )
                        self._save_state()
                        try:
                            self.notifier.send_message(
                                f"🚨 <b>[MCX EXIT FAILED]</b>\n<b>{pos.symbol}</b> {pos.direction} ({pos.horizon})\n"
                                f"Reason: <code>{exit_dec.reason}</code>\nStatus: <code>{pos.status}</code>\n"
                                f"<b>Position is STILL OPEN at the broker.</b> Retrying next tick."
                            )
                        except Exception:
                            pass
                        continue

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

                # Pre-Gate 1: Expiry resolution (must come first - the underlying future and the
                # option chain both have to be resolved against the OPTION's expiry, not today).
                expiries = self.instruments.tradable_expiries(sym, now.date())
                if not expiries:
                    continue
                target_expiry = expiries[0]
                dte = max(1, (target_expiry - now.date()).days)

                fut_info = self.instruments.resolve_underlying(sym, target_expiry)
                if not fut_info:
                    continue
                token = fut_info.get("instrument_token")
                if not token:
                    continue

                bars_5m = self._completed_bars(token, "5m", now)
                bars_15m = self._completed_bars(token, "15m", now)
                bars_1h = self._completed_bars(token, "1h", now)
                bars_1d = self._historical_bars(token, "1d", now, lookback_days=200)
                if len(bars_15m) < 20:
                    logger.debug("Insufficient completed 15m bars for %s (%d)", sym, len(bars_15m))
                    continue

                last_bar_end = bars_15m["bar_end"].iloc[-1]
                if self._last_evaluated_bar.get(sym) == last_bar_end:
                    continue  # Already evaluated on this completed 15m candle; do not re-scan until next bar closes

                futures_ltp = float(bars_15m["close"].iloc[-1])
                atr_15m_series = atr_from_bars(bars_15m, 14)
                atr_15m = float(atr_15m_series.iloc[-1]) if not atr_15m_series.empty else 0.0
                atr_1d_series = atr_from_bars(bars_1d, 14)
                atr_daily = float(atr_1d_series.iloc[-1]) if not atr_1d_series.empty else atr_15m * 4.0

                # Real ATM implied vol and realised vol for the IV/RV gate.
                atm_iv = self._atm_iv(sym, target_expiry, futures_ltp, dte)
                realized_vol = self._realized_vol(bars_1d)

                # Technical evaluation (the gateway takes a TechnicalSnapshot, not loose frames)
                snapshot = TechnicalSnapshot(
                    symbol=sym,
                    underlying_future=str(fut_info.get("tradingsymbol") or sym),
                    ltp=futures_ltp,
                    bars_5m=bars_5m,
                    bars_15m=bars_15m,
                    bars_1h=bars_1h,
                    bars_1d_adjusted=bars_1d,
                    atm_iv=atm_iv,
                    pcr=0.0,
                    call_wall=None,
                    put_wall=None,
                )
                tech_verdict = self.technical.evaluate(snapshot, now)
                if tech_verdict.direction == "NEUTRAL":
                    self._last_evaluated_bar[sym] = last_bar_end
                    continue

                # Pre-Gate 2: Minimum technical confidence threshold
                if tech_verdict.confidence < self.cfg.min_tech_confidence:
                    logger.debug("Technical confidence %.2f below threshold %.2f for %s; skipping LLM call", tech_verdict.confidence, self.cfg.min_tech_confidence, sym)
                    self._last_evaluated_bar[sym] = last_bar_end
                    continue

                # Pre-Gate 3: IV/RV filter check (blocks LLM if market IV percentile is low)
                iv_ok, iv_reason, iv_mode = self.iv_store.passes_filter(
                    sym,
                    current_iv=atm_iv,
                    realized_vol=realized_vol,
                    min_pct=self.cfg.min_iv_percentile,
                    min_iv_rv=self.cfg.min_iv_rv_ratio,
                    dte=dte,
                )
                iv_pct_value = self.iv_store.iv_percentile(sym, atm_iv, dte=dte) if atm_iv > 0 else None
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
                ltp = futures_ltp
                atr = atr_15m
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
                    iv_percentile=iv_pct_value or 0.0,
                    iv_mode=iv_mode,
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
                    iv=atm_iv if atm_iv > 0 else 0.30,
                    atr_daily=atr_daily,
                    spec=spec,
                    cfg=self.cfg,
                )
                if not isinstance(choice, SpreadChoice):
                    logger.debug("Spread selection skipped for %s: %s", sym, choice.detail)
                    continue

                lots = self.risk.calculate_lots(
                    spec=spec,
                    # Size on the loss actually incurred at the stop: the exit fires when the
                    # close cost is ~2x the credit, i.e. a loss of ~1x the credit. The old
                    # 2.0x/2.5x factor sized against a stop that never triggers.
                    stop_loss_pts=choice.credit_pts,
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
                    f"⚠️ <b>[MCX Desk Warning]</b>: configured Gemini model "
                    f"<code>{self.cfg.gemini_model}</code> is not usable. "
                    "The LLM Gateway will fall back to gemini-3.5-flash-lite if that works, "
                    "otherwise it stays fail-safe NEUTRAL. Check GEMINI_MODEL / GEMINI_API_KEY."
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
