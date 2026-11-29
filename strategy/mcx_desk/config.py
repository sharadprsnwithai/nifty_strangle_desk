"""Configuration loader for the MCX Directional Option-Selling Desk."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class McxDeskConfig:
    watchlist: List[str]
    gemini_api_key: str
    gemini_model: str
    llm_cache_ttl_seconds: int
    max_llm_calls_per_day: int
    min_llm_conviction: str
    min_tech_confidence: float
    llm_can_downgrade_horizon: bool
    llm_flip_action: str
    max_concurrent_positions: int
    daily_max_loss: float
    per_trade_max_loss: float
    weekly_max_loss: float
    max_worst_case_inr: float
    max_trades_per_day: int
    cooldown_minutes: int
    max_consecutive_losses: int
    precious_intraday_enabled: bool
    allow_naked_intraday: bool
    allow_expiry_day_entry: bool
    hold_through_events: bool
    allow_protected_market_exit: bool
    margin_precheck: str
    brokerage_per_order_inr: float
    min_iv_percentile: float
    min_iv_rv_ratio: float
    min_iv_history_sessions: int
    iv_snapshot_ist: str
    min_credit_width: float
    max_credit_width: float
    min_net_edge_fraction: float
    eod_flatten_buffer_min: int
    watchdog_stale_seconds: int
    enable_kronos_gateway: bool
    live_enabled: bool
    live_max_lots: int
    risk_free_rate: float = 0.065
    paper_state_file: str = "data/mcx_paper_state.json"
    live_state_file: str = "data/mcx_live_state.json"
    verdict_log_file: str = "data/mcx_verdict_log.csv"
    trade_details_file: str = "data/mcx_trade_details.csv"
    heartbeat_file: str = "data/mcx_heartbeat.json"
    watchdog_latch_file: str = "data/mcx_watchdog.latch"
    killswitch_file: str = "data/mcx_killswitch"
    iv_history_file: str = "data/mcx_iv_history.json"
    macro_events_file: str = "data/macro_events.json"
    preflight_file: str = "data/mcx_preflight.json"


def load_config() -> McxDeskConfig:
    watchlist_raw = os.getenv("MCX_WATCHLIST", "CRUDEOILM,NATGASMINI,GOLDM,SILVERM")
    watchlist = [s.strip().upper() for s in watchlist_raw.split(",") if s.strip()]
    daily_max = float(os.getenv("MCX_DAILY_MAX_LOSS", "15000"))
    per_trade = float(os.getenv("MCX_PER_TRADE_MAX_LOSS", str(daily_max / 3.0)))
    return McxDeskConfig(
        watchlist=watchlist,
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        llm_cache_ttl_seconds=int(os.getenv("LLM_CACHE_TTL_SECONDS", "1800")),
        max_llm_calls_per_day=int(os.getenv("MAX_LLM_CALLS_PER_DAY", "60")),
        min_llm_conviction=os.getenv("MIN_LLM_CONVICTION", "MEDIUM").upper(),
        min_tech_confidence=float(os.getenv("MIN_TECH_CONFIDENCE", "0.65")),
        llm_can_downgrade_horizon=os.getenv("LLM_CAN_DOWNGRADE_HORIZON", "true").lower() == "true",
        llm_flip_action=os.getenv("LLM_FLIP_ACTION", "close").lower(),
        max_concurrent_positions=int(os.getenv("MCX_MAX_CONCURRENT_POSITIONS", "2")),
        daily_max_loss=daily_max,
        per_trade_max_loss=per_trade,
        weekly_max_loss=float(os.getenv("MCX_WEEKLY_MAX_LOSS", str(daily_max * 2.0))),
        max_worst_case_inr=float(os.getenv("MCX_MAX_WORST_CASE_INR", str(daily_max * 1.5))),
        max_trades_per_day=int(os.getenv("MAX_TRADES_PER_DAY", "4")),
        cooldown_minutes=int(os.getenv("MCX_COOLDOWN_MINUTES", "60")),
        max_consecutive_losses=int(os.getenv("MCX_MAX_CONSECUTIVE_LOSSES", "3")),
        precious_intraday_enabled=os.getenv("PRECIOUS_INTRADAY_ENABLED", "false").lower() == "true",
        allow_naked_intraday=os.getenv("ALLOW_NAKED_INTRADAY", "false").lower() == "true",
        allow_expiry_day_entry=os.getenv("ALLOW_EXPIRY_DAY_ENTRY", "false").lower() == "true",
        hold_through_events=os.getenv("HOLD_THROUGH_EVENTS", "false").lower() == "true",
        allow_protected_market_exit=os.getenv("ALLOW_PROTECTED_MARKET_EXIT", "false").lower() == "true",
        margin_precheck=os.getenv("MARGIN_PRECHECK", "warn").lower(),
        brokerage_per_order_inr=float(os.getenv("MCX_BROKERAGE_PER_ORDER_INR", "20.0")),
        min_iv_percentile=float(os.getenv("MIN_IV_PERCENTILE", "40")),
        min_iv_rv_ratio=float(os.getenv("MIN_IV_RV_RATIO", "1.0")),
        min_iv_history_sessions=int(os.getenv("MIN_IV_HISTORY_SESSIONS", "60")),
        iv_snapshot_ist=os.getenv("IV_SNAPSHOT_IST", "18:30"),
        min_credit_width=float(os.getenv("MIN_CREDIT_WIDTH", "0.15")),
        max_credit_width=float(os.getenv("MAX_CREDIT_WIDTH", "0.40")),
        min_net_edge_fraction=float(os.getenv("MIN_NET_EDGE_FRACTION", "0.60")),
        eod_flatten_buffer_min=int(os.getenv("EOD_FLATTEN_BUFFER_MIN", "20")),
        watchdog_stale_seconds=int(os.getenv("WATCHDOG_STALE_SECONDS", "60")),
        enable_kronos_gateway=os.getenv("ENABLE_KRONOS_GATEWAY", "false").lower() == "true",
        live_enabled=os.getenv("MCX_LIVE_ENABLED", "false").lower() == "true",
        live_max_lots=int(os.getenv("LIVE_MAX_LOTS", "1")),
    )
