"""Persisted risk state, sizing, portfolio guards, and prioritized exit lifecycle."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, time, timedelta
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from strategy.mcx_desk.config import McxDeskConfig
from strategy.mcx_desk.models import McxPosition
from strategy.mcx_desk.session import SessionInfo
from strategy.mcx_desk.specs import CommoditySpec

IST = ZoneInfo("Asia/Kolkata")


@dataclass
class RiskState:
    session_date: str
    week_start: str
    trades_today: int = 0
    consecutive_losses: int = 0
    daily_pnl_inr: float = 0.0
    weekly_pnl_inr: float = 0.0
    last_stop_out: Dict[str, str] = field(default_factory=dict)
    stop_outs_today: Dict[str, List[str]] = field(default_factory=dict)
    halted_reason: Optional[str] = None

    def roll_if_needed(self, now_ist: datetime) -> None:
        today_s = now_ist.date().isoformat()
        week_s = (now_ist.date() - timedelta(days=now_ist.date().weekday())).isoformat()
        if self.session_date != today_s:
            self.session_date = today_s
            self.trades_today = 0
            self.daily_pnl_inr = 0.0
            self.stop_outs_today = {}
            self.halted_reason = None
        if self.week_start != week_s:
            self.week_start = week_s
            self.weekly_pnl_inr = 0.0
            self.consecutive_losses = 0

    def record_stop_out(self, symbol: str, now_ist: datetime, direction: str = "") -> None:
        sym = symbol.upper()
        self.last_stop_out[sym] = now_ist.isoformat()
        if direction:
            self.stop_outs_today.setdefault(sym, []).append(direction)

    def record_trade_exit(self, pnl: float) -> None:
        self.daily_pnl_inr += pnl
        self.weekly_pnl_inr += pnl
        if pnl < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RiskState":
        return cls(**data)


@dataclass(frozen=True)
class ExitDecision:
    reason: str
    urgency: str = "URGENT"


class RiskManager:
    def __init__(self, cfg: McxDeskConfig) -> None:
        self.cfg = cfg

    def calculate_lots(
        self,
        spec: CommoditySpec,
        stop_loss_pts: float,
        max_loss_pts: float,
        paper_mode: bool = True,
    ) -> int:
        if stop_loss_pts <= 0 or spec.rupees_per_point <= 0:
            return 0
        sl_inr_per_lot = stop_loss_pts * spec.rupees_per_point
        lots = int(self.cfg.per_trade_max_loss // sl_inr_per_lot)
        if lots <= 0:
            return 0
        cap = spec.max_lots if paper_mode else min(spec.max_lots, self.cfg.live_max_lots)
        lots = min(lots, cap)
        # Worst case is the spread going to full width (width - credit). Cap it at ONE
        # per-trade budget: the previous 2.0 multiplier allowed double the configured risk.
        if (max_loss_pts * spec.rupees_per_point * lots) > self.cfg.per_trade_max_loss:
            return 0
        return lots

    def can_enter(
        self,
        symbol: str,
        horizon: str,
        dte: int,
        now_ist: datetime,
        open_positions: List[McxPosition],
        state: RiskState,
        proposed_max_loss_inr: float,
        spec: Optional[CommoditySpec] = None,
        direction: str = "",
        blackout_active: bool = False,
    ) -> Tuple[bool, str]:
        if blackout_active:
            return False, "EVENT_BLACKOUT"
        if state.halted_reason:
            return False, f"HALTED:{state.halted_reason}"
        if state.daily_pnl_inr <= -self.cfg.daily_max_loss:
            return False, "DAILY_MAX_LOSS"
        if state.weekly_pnl_inr <= -self.cfg.weekly_max_loss:
            return False, "WEEKLY_MAX_LOSS"
        if state.consecutive_losses >= self.cfg.max_consecutive_losses:
            return False, "CONSECUTIVE_LOSSES"
        if state.trades_today >= self.cfg.max_trades_per_day:
            return False, "MAX_TRADES_PER_DAY"

        sym = symbol.upper()
        bucket = spec.bucket if spec else ("ENERGY" if sym in ("CRUDEOIL", "CRUDEOILM", "NATURALGAS", "NATGASMINI") else "PRECIOUS")

        if horizon == "INTRADAY" and bucket == "PRECIOUS" and not self.cfg.precious_intraday_enabled:
            return False, "PRECIOUS_INTRADAY_DISABLED"
        if horizon == "POSITIONAL" and dte < 2:
            return False, "DTE_TOO_LOW_POSITIONAL"
        if horizon == "INTRADAY" and dte == 0 and not self.cfg.allow_expiry_day_entry:
            return False, "EXPIRY_DAY_BLOCKED"

        if len(open_positions) >= self.cfg.max_concurrent_positions:
            return False, "MAX_CONCURRENT_POSITIONS"
        if any(p.bucket == bucket and p.status == "OPEN" for p in open_positions):
            return False, "BUCKET_OCCUPIED"

        # Aggregate worst-case max loss across open spreads + proposed
        open_worst = sum(
            max(0.0, p.spread_width_pts - p.net_credit_pts) * p.rupees_per_point * p.short_leg.lots
            for p in open_positions
            if p.status == "OPEN"
        )
        if (open_worst + proposed_max_loss_inr) > self.cfg.max_worst_case_inr:
            return False, "WORST_CASE_CAP"

        # Cooldown after stop-out
        last_so = state.last_stop_out.get(sym)
        if last_so:
            so_dt = datetime.fromisoformat(last_so)
            if (now_ist - so_dt) < timedelta(minutes=self.cfg.cooldown_minutes):
                return False, "COOLDOWN"

        if direction and state.stop_outs_today.get(sym, []).count(direction) >= 2:
            return False, "SAME_DIR_STOPOUT_LIMIT"

        # Liquid entry window
        start_s = spec.entry_start_ist if spec else "17:00"
        end_s = spec.entry_end_ist if spec else "22:00"
        sh, sm = (int(x) for x in start_s.split(":"))
        eh, em = (int(x) for x in end_s.split(":"))
        t_now = now_ist.time()
        if not (time(sh, sm) <= t_now <= time(eh, em)):
            return False, "OUTSIDE_ENTRY_WINDOW"

        return True, "OK"

    def evaluate_exit(
        self,
        pos: McxPosition,
        quotes: Dict[str, dict],
        completed_5m_close: Optional[float],
        dte: int,
        session: SessionInfo,
        now_ist: datetime,
        blackout_flatten: bool = False,
        thesis_flipped: bool = False,
        llm_flip: bool = False,
    ) -> Optional[ExitDecision]:
        # 1. Broker square-off guard (intraday)
        if pos.horizon == "INTRADAY" and now_ist.time() >= session.flatten_time(self.cfg.eod_flatten_buffer_min):
            return ExitDecision("BROKER_SQUAREOFF_GUARD")

        # 2. Event blackout flatten
        if blackout_flatten:
            return ExitDecision("BLACKOUT_FLATTEN")

        # 3. 1 DTE positional expiry guard (15:00 IST)
        if pos.horizon == "POSITIONAL" and dte <= 1 and now_ist.time() >= time(15, 0):
            return ExitDecision("EXPIRY_GUARD")

        # 4. Thesis-loss exits
        if thesis_flipped:
            return ExitDecision("THESIS_LOSS:TECH_FLIP")
        if llm_flip:
            if pos.horizon == "INTRADAY" or self.cfg.llm_flip_action == "close":
                return ExitDecision("THESIS_LOSS:LLM_FLIP")
            pos.stop_cost_pts = min(pos.stop_cost_pts, pos.net_credit_pts)

        # Executable closing cost: short.ask - long.bid
        s_q = quotes.get(pos.short_leg.tradingsymbol, {})
        s_ask = float(s_q.get("ask") or 0.0)
        h_bid = 0.0
        if pos.hedge_leg is not None:
            h_q = quotes.get(pos.hedge_leg.tradingsymbol, {})
            h_bid = float(h_q.get("bid") or 0.0)
        close_cost = s_ask - h_bid if s_ask > 0 else pos.net_credit_pts

        # 5. Underlying invalidation on completed 5m bar (immediate stop)
        if completed_5m_close is not None and pos.invalidation_level_pts > 0:
            if pos.direction == "BULLISH" and completed_5m_close < pos.invalidation_level_pts:
                return ExitDecision("STOP")
            if pos.direction == "BEARISH" and completed_5m_close > pos.invalidation_level_pts:
                return ExitDecision("STOP")

        # 6. Executable-cost stop (2-poll confirmation)
        if close_cost >= pos.stop_cost_pts:
            pos.stop_confirm_count += 1
            if pos.stop_confirm_count >= 2:
                return ExitDecision("STOP")
            return None
        pos.stop_confirm_count = 0

        # 7. Profit-lock trail (+30% decay -> lock +10% credit)
        if not pos.trailed_to_lock and close_cost <= pos.net_credit_pts * 0.70:
            pos.trailed_to_lock = True
            pos.stop_cost_pts = round(pos.net_credit_pts * 0.90, 4)

        # 8. Target
        if close_cost <= pos.target_cost_pts:
            return ExitDecision("TARGET", urgency="NORMAL")

        return None
