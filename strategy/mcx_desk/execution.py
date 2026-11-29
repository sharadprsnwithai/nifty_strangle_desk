"""MCX option spread selector, Decimal tick rounding, hedge-first entry & short-first exit."""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
from typing import Any, Dict, List, Literal, Optional, Tuple

logger = logging.getLogger("strategy.mcx_desk.execution")

from strategy.mcx_desk.config import McxDeskConfig
from strategy.mcx_desk.models import ConsensusSignal, McxPosition, TradeLeg
from strategy.mcx_desk.pricing import black76_abs_delta, expected_move
from strategy.mcx_desk.specs import CommoditySpec


@dataclass(frozen=True)
class SkipReason:
    code: str
    detail: str


@dataclass(frozen=True)
class SpreadChoice:
    short_row: dict
    hedge_row: Optional[dict]
    credit_pts: float
    width_pts: float
    net_edge_inr: float


def round_to_tick(
    price: Decimal,
    tick_size: Decimal,
    mode: Literal["nearest", "up", "down"] = "nearest",
) -> Decimal:
    if tick_size <= 0:
        return price
    steps = price / tick_size
    if mode == "up":
        rounded = steps.to_integral_value(rounding=ROUND_CEILING)
    elif mode == "down":
        rounded = steps.to_integral_value(rounding=ROUND_FLOOR)
    else:
        rounded = steps.to_integral_value(rounding=ROUND_HALF_UP)
    return rounded * tick_size


def classify_rejection(message: str) -> str:
    low = message.lower()
    if "margin" in low or "insufficient" in low:
        return "MARGIN"
    if "blocked" in low or "illiquid" in low:
        return "BLOCKED_CONTRACT"
    if "circuit" in low or "price band" in low or "dpr" in low:
        return "PRICE_BAND"
    if "static ip" in low or "ip" in low:
        return "STATIC_IP"
    if "rate" in low or "too many" in low:
        return "RATE_LIMIT"
    return "OTHER"


def _passes_liquidity(row: dict, spec: CommoditySpec) -> bool:
    bid, ask, mid = float(row.get("bid") or 0), float(row.get("ask") or 0), float(row.get("mid") or 0)
    if bid <= 0 or ask <= 0 or mid <= 0 or ask < bid:
        return False
    tick = float(row.get("tick_size") or spec.tick_size or 0.05)
    max_spread = max(spec.max_spread_pct * mid, spec.spread_tick_floor * tick)
    if (ask - bid) > max_spread:
        return False
    if int(row.get("oi") or 0) < spec.min_oi or int(row.get("volume") or 0) < spec.min_volume:
        return False
    return True


def select_spread_legs(
    chain: List[dict],
    signal: ConsensusSignal,
    futures_price: float,
    dte: int,
    iv: float,
    atr_daily: float,
    spec: CommoditySpec,
    cfg: McxDeskConfig,
) -> SpreadChoice | SkipReason:
    opt_type = "PE" if signal.direction == "BULLISH" else "CE"
    t_years = max(dte, 1) / 365.0
    hold_days = 1.0 if signal.horizon == "INTRADAY" else 5.0
    em = expected_move(futures_price, iv, hold_days) if iv > 0 else 0.85 * atr_daily

    side_rows = [r for r in chain if r.get("option_type") == opt_type]
    liquid_rows = [r for r in side_rows if _passes_liquidity(r, spec)]
    if not liquid_rows:
        return SkipReason("LIQUIDITY", f"No liquid {opt_type} strikes for {spec.symbol}")

    # Sort closest-to-ATM -> deeper OTM
    liquid_rows.sort(key=lambda r: float(r["strike"]), reverse=(opt_type == "PE"))

    wing_strikes = spec.intraday_wing_strikes if signal.horizon == "INTRADAY" else spec.positional_wing_strikes
    best: Optional[SpreadChoice] = None
    saw_delta = False
    saw_cw = False

    for i, short in enumerate(liquid_rows):
        k_short = float(short["strike"])
        dist = (futures_price - k_short) if opt_type == "PE" else (k_short - futures_price)
        if dist <= 0:
            continue
        abs_delta = black76_abs_delta(futures_price, k_short, t_years, iv, opt_type, cfg.risk_free_rate) if iv > 0 else 0.25
        if not ((0.18 <= abs_delta <= 0.35) or dist >= em):
            continue
        saw_delta = True

        for j in range(i + 1, min(len(liquid_rows), i + wing_strikes + 3)):
            wing = liquid_rows[j]
            width = abs(float(wing["strike"]) - k_short)
            if width <= 0:
                continue
            credit = float(short["bid"]) - float(wing["ask"])
            if credit <= 0:
                continue
            cw = credit / width
            if not (cfg.min_credit_width <= cw <= cfg.max_credit_width):
                continue
            saw_cw = True

            credit_inr = credit * spec.rupees_per_point
            costs_inr = 4.0 * cfg.brokerage_per_order_inr + 0.001 * credit_inr
            net_edge = credit_inr - costs_inr
            if net_edge < cfg.min_net_edge_fraction * credit_inr:
                continue

            if best is None or net_edge > best.net_edge_inr:
                best = SpreadChoice(short_row=short, hedge_row=wing, credit_pts=credit, width_pts=width, net_edge_inr=net_edge)

    if best is not None:
        return best
    if not saw_delta:
        return SkipReason("NO_LISTED_DELTA", f"No {opt_type} strikes matched delta/EM")
    if not saw_cw:
        return SkipReason("CREDIT_WIDTH", f"No spread in credit/width [{cfg.min_credit_width}, {cfg.max_credit_width}]")
    return SkipReason("COST_GATE", "Round-trip costs exceed allowed edge threshold")


class McxExecutor:
    def __init__(self, order_manager: Any, paper_mode: bool = True, allow_protected_market_exit: bool = False) -> None:
        self.om = order_manager
        self.paper_mode = paper_mode
        self.allow_protected_market_exit = allow_protected_market_exit

    @staticmethod
    def _entry_ladder(row: dict, side: str, max_slippage_pct: float) -> List[float]:
        mid = float(row["mid"])
        bid = float(row["bid"])
        ask = float(row["ask"])
        tick = Decimal(str(row.get("tick_size") or 0.05))
        if side == "BUY":
            p1 = float(round_to_tick(Decimal(str(mid)), tick, "down"))
            p2 = float(round_to_tick(Decimal(str(ask)), tick, "up"))
            p3 = float(round_to_tick(Decimal(str(ask * (1.0 + max_slippage_pct))), tick, "up"))
            return [p1, p2, p3]
        p1 = float(round_to_tick(Decimal(str(mid)), tick, "up"))
        p2 = float(round_to_tick(Decimal(str(bid)), tick, "down"))
        p3 = float(round_to_tick(Decimal(str(max(float(tick), bid * (1.0 - max_slippage_pct)))), tick, "down"))
        return [p1, p2, p3]

    @staticmethod
    def _urgent_exit_ladder(quote: dict, side: str, tick_size: float) -> List[float]:
        bid = float(quote["bid"])
        ask = float(quote["ask"])
        mid = 0.5 * (bid + ask)
        tick = Decimal(str(tick_size))
        spread = max(ask - bid, float(tick))
        if side == "BUY":
            return [
                float(round_to_tick(Decimal(str(mid)), tick, "up")),
                float(round_to_tick(Decimal(str(ask)), tick, "up")),
                float(round_to_tick(Decimal(str(ask + spread)), tick, "up")),
            ]
        return [
            float(round_to_tick(Decimal(str(mid)), tick, "down")),
            float(round_to_tick(Decimal(str(bid)), tick, "down")),
            float(round_to_tick(Decimal(str(max(float(tick), bid - spread))), tick, "down")),
        ]

    def enter_position(
        self,
        signal: ConsensusSignal,
        choice: SpreadChoice,
        lots: int,
        spec: CommoditySpec,
        underlying_future: str,
        expiry_date: str,
        invalidation_level_pts: float,
        now_ist: datetime,
    ) -> Optional[McxPosition]:
        qty = lots * spec.lot_size
        product: Literal["MIS", "NRML"] = "MIS" if (signal.horizon == "INTRADAY" and spec.mis_allowed) else "NRML"
        tick = float(choice.short_row.get("tick_size") or spec.tick_size)

        if self.paper_mode:
            # Pessimistic paper fills: sell at bid, buy at ask
            short_px = float(choice.short_row["bid"])
            hedge_px = float(choice.hedge_row["ask"]) if choice.hedge_row else 0.0
            hedge_oid = f"PAPER-H-{uuid.uuid4().hex[:6]}" if choice.hedge_row else None
            short_oid = f"PAPER-S-{uuid.uuid4().hex[:6]}"
            logger.info(
                "[PAPER ENTRY] %s %s %s: Short %s @ %.2f, Hedge %s @ %.2f, Lots=%d",
                spec.symbol,
                signal.direction,
                signal.horizon,
                choice.short_row["tradingsymbol"],
                short_px,
                choice.hedge_row["tradingsymbol"] if choice.hedge_row else "NONE",
                hedge_px,
                lots,
            )
        else:
            hedge_px = 0.0
            hedge_oid = None
            if choice.hedge_row is not None:
                h_sym = choice.hedge_row["tradingsymbol"]
                h_ladder = self._entry_ladder(choice.hedge_row, "BUY", spec.max_slippage_pct)
                logger.info("[LIVE ENTRY] Placing hedge BUY order: %s qty=%d ladder=%s", h_sym, qty, h_ladder)
                h_res = self.om.place_limit_with_retries(
                    tradingsymbol=h_sym,
                    exchange="MCX",
                    side="BUY",
                    quantity=qty,
                    product=product,
                    price_ladder=h_ladder,
                    tick_size=float(choice.hedge_row.get("tick_size") or tick),
                )
                if h_res.get("status") != "COMPLETE":
                    logger.warning("[LIVE ENTRY] Hedge BUY order failed/rejected for %s: %s", h_sym, h_res)
                    return None
                hedge_px = float(h_res["fill_price"])
                hedge_oid = h_res["order_id"]
                logger.info("[LIVE ENTRY] Hedge leg FILLED: %s @ %.2f (oid=%s)", h_sym, hedge_px, hedge_oid)

            s_sym = choice.short_row["tradingsymbol"]
            s_ladder = self._entry_ladder(choice.short_row, "SELL", spec.max_slippage_pct)
            logger.info("[LIVE ENTRY] Placing short SELL order: %s qty=%d ladder=%s", s_sym, qty, s_ladder)
            s_res = self.om.place_limit_with_retries(
                tradingsymbol=s_sym,
                exchange="MCX",
                side="SELL",
                quantity=qty,
                product=product,
                price_ladder=s_ladder,
                tick_size=tick,
            )
            if s_res.get("status") != "COMPLETE":
                logger.error("[LIVE ENTRY] Short SELL order failed/rejected for %s: %s", s_sym, s_res)
                # Hedge-first rollback
                if choice.hedge_row is not None and hedge_oid is not None:
                    h_sym = choice.hedge_row["tradingsymbol"]
                    logger.warning("[LIVE ROLLBACK] Rolling back hedge leg %s with urgent SELL ladder", h_sym)
                    self.om.place_limit_with_retries(
                        tradingsymbol=h_sym,
                        exchange="MCX",
                        side="SELL",
                        quantity=qty,
                        product=product,
                        price_ladder=self._urgent_exit_ladder(choice.hedge_row, "SELL", float(choice.hedge_row.get("tick_size") or tick)),
                        tick_size=float(choice.hedge_row.get("tick_size") or tick),
                    )
                return None
            short_px = float(s_res["fill_price"])
            short_oid = s_res["order_id"]
            logger.info("[LIVE ENTRY] Short leg FILLED: %s @ %.2f (oid=%s)", s_sym, short_px, short_oid)

        net_credit = short_px - hedge_px
        stop_mult = 2.0 if signal.horizon == "INTRADAY" else 2.5  # cost = 1.0x or 1.5x loss above credit
        target_mult = 0.25 if signal.horizon == "INTRADAY" else 0.35

        short_leg = TradeLeg(
            tradingsymbol=choice.short_row["tradingsymbol"],
            exchange="MCX",
            side="SELL",
            option_type=choice.short_row["option_type"],
            strike=float(choice.short_row["strike"]),
            lots=lots,
            quantity=qty,
            entry_price_pts=short_px,
            tick_size=tick,
            order_id=short_oid,
        )
        hedge_leg = (
            TradeLeg(
                tradingsymbol=choice.hedge_row["tradingsymbol"],
                exchange="MCX",
                side="BUY",
                option_type=choice.hedge_row["option_type"],
                strike=float(choice.hedge_row["strike"]),
                lots=lots,
                quantity=qty,
                entry_price_pts=hedge_px,
                tick_size=float(choice.hedge_row.get("tick_size") or tick),
                order_id=hedge_oid,
            )
            if choice.hedge_row is not None
            else None
        )
        tech_rat = next((v.rationale for v in signal.verdicts if v.gateway_name == "technical"), "")
        llm_rat = next((v.rationale for v in signal.verdicts if v.gateway_name == "llm_gemini"), "")

        return McxPosition(
            position_id=f"MCX-{uuid.uuid4().hex[:8]}",
            evaluation_id=signal.evaluation_id,
            symbol=signal.symbol,
            bucket=signal.bucket,
            direction=signal.direction,
            horizon=signal.horizon,
            product=product,
            underlying_future=underlying_future,
            expiry_date=expiry_date,
            entry_time=now_ist.isoformat(),
            net_credit_pts=net_credit,
            spread_width_pts=choice.width_pts,
            rupees_per_point=spec.rupees_per_point,
            short_leg=short_leg,
            hedge_leg=hedge_leg,
            stop_cost_pts=round(net_credit * stop_mult, 4),
            target_cost_pts=round(net_credit * target_mult, 4),
            invalidation_level_pts=invalidation_level_pts,
            technical_rationale=tech_rat,
            llm_rationale=llm_rat,
        )

    def exit_position(
        self,
        pos: McxPosition,
        quotes: Dict[str, dict],
        reason: str,
        now_ist: datetime,
    ) -> McxPosition:
        s_sym = pos.short_leg.tradingsymbol
        s_q = quotes[s_sym]

        if self.paper_mode:
            s_exit_px = float(s_q["ask"])
            pos.short_leg.exit_price_pts = s_exit_px
            pos.short_leg.exit_order_id = f"PAPER-XS-{uuid.uuid4().hex[:6]}"
            h_exit_px = 0.0
            if pos.hedge_leg is not None:
                h_q = quotes[pos.hedge_leg.tradingsymbol]
                h_exit_px = float(h_q["bid"])
                pos.hedge_leg.exit_price_pts = h_exit_px
                pos.hedge_leg.exit_order_id = f"PAPER-XH-{uuid.uuid4().hex[:6]}"
        else:
            # Short leg FIRST on spread exit!
            s_res = self.om.place_limit_with_retries(
                tradingsymbol=s_sym,
                exchange="MCX",
                side="BUY",
                quantity=pos.short_leg.quantity,
                product=pos.product,
                price_ladder=self._urgent_exit_ladder(s_q, "BUY", pos.short_leg.tick_size),
                tick_size=pos.short_leg.tick_size,
            )
            if s_res.get("status") != "COMPLETE":
                pos.status = "EXIT_FAILED"
                pos.exit_reason = f"{reason}:SHORT_EXIT_FAILED"
                logger.critical(
                    "🚨 [CRITICAL EXIT FAILURE] Short leg BUY failed to complete for position %s (%s)! Status: %s. Order: %s",
                    pos.position_id,
                    s_sym,
                    s_res.get("status"),
                    s_res,
                )
                return pos
            s_exit_px = float(s_res["fill_price"])
            pos.short_leg.exit_price_pts = s_exit_px
            pos.short_leg.exit_order_id = s_res["order_id"]
            logger.info("[LIVE EXIT] Short leg closed: %s @ %.2f (oid=%s)", s_sym, s_exit_px, s_res["order_id"])

            h_exit_px = 0.0
            if pos.hedge_leg is not None:
                h_sym = pos.hedge_leg.tradingsymbol
                h_q = quotes[h_sym]
                h_res = self.om.place_limit_with_retries(
                    tradingsymbol=h_sym,
                    exchange="MCX",
                    side="SELL",
                    quantity=pos.hedge_leg.quantity,
                    product=pos.product,
                    price_ladder=self._urgent_exit_ladder(h_q, "SELL", pos.hedge_leg.tick_size),
                    tick_size=pos.hedge_leg.tick_size,
                )
                if h_res.get("status") != "COMPLETE":
                    pos.status = "EXIT_FAILED"
                    pos.exit_reason = f"{reason}:HEDGE_EXIT_FAILED"
                    logger.critical(
                        "🚨 [CRITICAL EXIT FAILURE] Hedge leg SELL failed to complete for position %s (%s)! Status: %s. Order: %s",
                        pos.position_id,
                        h_sym,
                        h_res.get("status"),
                        h_res,
                    )
                    return pos
                h_exit_px = float(h_res["fill_price"])
                pos.hedge_leg.exit_price_pts = h_exit_px
                pos.hedge_leg.exit_order_id = h_res["order_id"]
                logger.info("[LIVE EXIT] Hedge leg closed: %s @ %.2f (oid=%s)", h_sym, h_exit_px, h_res["order_id"])

        close_cost_pts = s_exit_px - h_exit_px
        gross_pnl = (pos.net_credit_pts - close_cost_pts) * pos.rupees_per_point * pos.short_leg.lots
        pos.gross_pnl_inr = round(gross_pnl, 2)
        pos.realized_pnl_inr = round(gross_pnl - pos.costs_inr, 2)
        pos.status = "CLOSED"
        pos.exit_time = now_ist.isoformat()
        pos.exit_reason = reason
        logger.info(
            "[%s EXIT] Position %s (%s %s) CLOSED: Reason=%s, Net Credit=%.2f, Close Cost=%.2f, Realized PnL=₹%.2f",
            "PAPER" if self.paper_mode else "LIVE",
            pos.position_id,
            pos.symbol,
            pos.direction,
            reason,
            pos.net_credit_pts,
            close_cost_pts,
            pos.realized_pnl_inr,
        )
        return pos
