"""Orchestrator for the MCX Directional Option-Selling Desk."""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta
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
from strategy.mcx_desk.session import SessionInfo, session_for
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
        self.executor = McxExecutor(
            order_manager=getattr(kite, "order_manager", None),
            paper_mode=paper_mode,
            allow_protected_market_exit=cfg.allow_protected_market_exit,
        )

        self.positions: List[McxPosition] = []
        self.risk_state = RiskState(
            session_date=self.clock().date().isoformat(),
            week_start=(self.clock().date() - timedelta(days=self.clock().date().weekday())).isoformat(),
        )
        self.specs: Dict[str, CommoditySpec] = {}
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
            logger.warning("Could not load state from %s: %s", self.state_path, e)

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

    def _is_market_open(self, now_ist: datetime) -> bool:
        holiday, _ = is_mcx_trading_holiday(now_ist.date())
        if holiday:
            return False
        sess: SessionInfo = self.session_fn(now_ist.date())
        return sess.open <= now_ist.time() <= sess.close

    def run_once(self, now_ist: Optional[datetime] = None) -> Dict[str, Any]:
        now = now_ist or self.clock()
        self.risk_state.roll_if_needed(now)

        # 1. Check Gemini API key health once at startup / first run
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

        if not self._is_market_open(now):
            return {"status": "OFF_MARKET", "time": now.isoformat()}

        if is_killswitch_active(self.killswitch_path):
            logger.critical("Killswitch active at %s! Skipping run.", self.killswitch_path)
            self.notifier.send_message(
                f"🚨 <b>[MCX Desk HALT]</b>: Killswitch is ACTIVE at <code>{self.killswitch_path}</code>. Desk paused!"
            )
            return {"status": "KILLSWITCH_ACTIVE", "time": now.isoformat()}

        sess: SessionInfo = self.session_fn(now.date())
        write_heartbeat(self.cfg.heartbeat_file, now, "monitor", len([p for p in self.positions if p.status == "OPEN"]))

        return {"status": "OK", "time": now.isoformat(), "open_positions": len([p for p in self.positions if p.status == "OPEN"])}
