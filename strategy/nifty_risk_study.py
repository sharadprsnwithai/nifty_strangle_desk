"""Paper-only paired comparison of the existing NIFTY signals and hedged variants."""
from dataclasses import dataclass, field
from datetime import date, datetime, time
from math import erfc, isfinite, log, sqrt
from typing import Callable

from strategy.costs import calculate_trade_costs

Strike = tuple[str, int]
ORB_CUTOFF = time(13, 30)
EXIT = time(15, 10)


@dataclass(frozen=True)
class Quote:
    bid: float
    ask: float
    bid_qty: int
    ask_qty: int

    def executable(self, quantity: int) -> bool:
        return (
            isfinite(self.bid) and isfinite(self.ask)
            and 0 < self.bid <= self.ask
            and min(self.bid_qty, self.ask_qty) >= quantity
        )


@dataclass
class Leg:
    short: Strike
    wing: Strike | None
    entry: float
    wing_entry: float = 0.0
    trailed: bool = False
    pending_exit: str | None = None


@dataclass
class Variant:
    desk: str
    wing_width: int = 0
    roll: bool = False
    filter_range: bool = False
    delta_target: float | None = None
    legs: list[Leg] = field(default_factory=list)
    status: str = "WAITING"
    net: float = 0.0
    realized_gross: float = 0.0
    rolled: bool = False
    max_payoff_loss: float | None = None
    opened: list[Leg] = field(default_factory=list)


class RiskStudy:
    def __init__(
        self, session: date, quantity: int, wing_width: int = 200,
        morning_limit_pct: float = 0.60, risk_budget: float | None = None,
        orb_delta: float = 0.20,
    ):
        if quantity <= 0 or wing_width <= 0 or wing_width % 50:
            raise ValueError("Quantity must be positive, and wing width a positive multiple of 50")
        self.date = session
        self.quantity = quantity
        self.morning_limit_pct = morning_limit_pct
        self.risk_budget = risk_budget
        self.variants = {
            "orb_baseline": Variant("orb"),
            "orb_spread": Variant("orb", wing_width),
            "orb_delta_spread": Variant("orb", wing_width, delta_target=orb_delta),
            "strangle_baseline": Variant("strangle", roll=True),
            "strangle_no_roll": Variant("strangle"),
            "strangle_hedged": Variant("strangle", wing_width),
            "strangle_hedged_filtered": Variant("strangle", wing_width, filter_range=True),
        }

    def step(
        self, now: datetime, spot: float, orb: Strike | None, strangle: tuple[Strike, ...],
        morning_range_pct: float | None, get_quotes: Callable[[set[Strike]], dict[Strike, Quote]],
    ) -> None:
        current_time = now.time()
        candidates: dict[str, list[tuple[Strike, Strike | None]]] = {}
        needed: set[Strike] = set()
        for name, v in self.variants.items():
            if v.status == "OPEN":
                for leg in v.legs:
                    needed.add(leg.short)
                    if leg.wing is not None:
                        needed.add(leg.wing)
                    if v.roll and not v.rolled:
                        needed.add((leg.short[0], round(spot / 50) * 50))
            if v.status != "WAITING":
                continue
            shorts = ((orb,) if orb is not None else ()) if v.desk == "orb" else strangle
            if not shorts or current_time >= EXIT or (v.desk == "orb" and current_time > ORB_CUTOFF):
                continue
            if v.filter_range and (
                morning_range_pct is None or morning_range_pct >= self.morning_limit_pct
            ):
                v.status = "SKIPPED_RANGE"
                continue
            if v.delta_target is not None:
                option_type = shorts[0][0]
                atm = round(spot / 50) * 50
                direction = 1 if option_type == "CE" else -1
                shorts = tuple((option_type, atm + offset * direction) for offset in range(50, 1001, 50))
            pairs = [(short, self.wing_for(short, v.wing_width)) for short in shorts]
            candidates[name] = pairs
            for short, wing in pairs:
                needed.add(short)
                if wing is not None:
                    needed.add(wing)

        quotes = get_quotes(needed) if needed else {}
        usable = {key: quote for key, quote in quotes.items() if quote.executable(self.quantity)}
        for name, v in self.variants.items():
            if v.status == "OPEN":
                self._monitor(v, usable, spot, current_time)
            if name in candidates:
                pairs = candidates[name]
                if v.delta_target is not None:
                    pairs = select_delta_pair(pairs, usable, spot, v.delta_target)
                    if not pairs:
                        v.status = "SKIPPED_DELTA"
                        continue
                self._enter(v, usable, pairs)

    @staticmethod
    def wing_for(short: Strike, width: int) -> Strike | None:
        option_type, strike = short
        return (option_type, strike + (width if option_type == "CE" else -width)) if width else None

    def _enter(self, v: Variant, quotes: dict[Strike, Quote], pairs: list[tuple[Strike, Strike | None]]) -> None:
        if any(short not in quotes or (wing is not None and wing not in quotes) for short, wing in pairs):
            v.status = "SKIPPED_QUOTE"
            return
        legs = [Leg(short, wing, quotes[short].bid, quotes[wing].ask if wing is not None else 0.0)
                for short, wing in pairs]
        if v.wing_width:
            credits = [leg.entry - leg.wing_entry for leg in legs]
            if any(credit <= 0 or credit >= v.wing_width for credit in credits):
                v.status = "SKIPPED_CREDIT"
                return
            credit = sum(credits)
            if credit >= v.wing_width:
                v.status = "SKIPPED_CREDIT"
                return
            # Matched same-expiry spreads with equal wing widths. Intraday costs and
            # execution friction are excluded from this expiration-payoff measure.
            v.max_payoff_loss = (v.wing_width - credit) * self.quantity
            if self.risk_budget is not None and v.max_payoff_loss > self.risk_budget:
                v.status = "SKIPPED_BUDGET"
                return
        v.legs = legs
        v.opened.extend(legs)
        v.status = "OPEN"

    def _monitor(self, v: Variant, quotes: dict[Strike, Quote], spot: float, now: time) -> None:
        for leg in list(v.legs):
            if leg.short not in quotes:
                continue
            ask = quotes[leg.short].ask
            if v.desk == "orb" and ask <= leg.entry * 0.70:
                leg.trailed = True
            stop = leg.entry if leg.trailed else leg.entry * (1.50 if v.desk == "orb" else 1.70)
            target = leg.entry * (0.25 if v.desk == "orb" else 0.20)
            if now >= EXIT:
                leg.pending_exit = "EOD"
            elif leg.pending_exit is None:
                if ask >= stop:
                    leg.pending_exit = "STOP"
                elif ask <= target:
                    leg.pending_exit = "TARGET"
            if leg.pending_exit is None or (leg.wing is not None and leg.wing not in quotes):
                continue
            self._book(v, leg.entry, ask)
            if leg.wing is not None:
                # The cost calculator takes sell price first and buy price second.
                self._book(v, quotes[leg.wing].bid, leg.wing_entry)
            v.legs.remove(leg)
            if leg.pending_exit == "TARGET" and v.roll and not v.rolled and v.legs:
                other = v.legs[0]
                atm = (leg.short[0], round(spot / 50) * 50)
                if atm in quotes and other.short in quotes:
                    running = v.realized_gross + (other.entry - quotes[other.short].ask) * self.quantity
                    if running <= 0:
                        replacement = Leg(atm, None, quotes[atm].bid)
                        v.legs.append(replacement)
                        v.opened.append(replacement)
                        v.rolled = True
        if not v.legs:
            v.status = "CLOSED"

    def _book(self, v: Variant, sell: float, buy: float) -> None:
        costs = calculate_trade_costs(sell, buy, self.quantity, slippage_per_share=0, trade_date=self.date)
        v.realized_gross += costs["gross_pnl"]
        v.net += costs["net_pnl"]

    def result(self) -> dict[str, dict]:
        return {
            name: {"status": v.status, "net_pnl": round(v.net, 2) if v.status != "OPEN" else None,
                   "max_payoff_loss": v.max_payoff_loss, "rolled": v.rolled,
                   "legs": [{"short": leg.short, "wing": leg.wing} for leg in v.opened]}
            for name, v in self.variants.items()
        }


def select_delta_pair(
    pairs: list[tuple[Strike, Strike | None]], quotes: dict[Strike, Quote],
    spot: float, target: float,
) -> list[tuple[Strike, Strike | None]]:
    ranked = []
    for short, wing in pairs:
        if wing is None or short not in quotes or wing not in quotes or spot <= 0:
            continue
        quote = quotes[short]
        if quote.bid <= quotes[wing].ask:
            continue
        delta = quote_delta(spot, short, (quote.bid + quote.ask) / 2)
        if delta is not None:
            ranked.append((abs(delta - target), short, wing))
    if not ranked:
        return []
    error, short, wing = min(ranked)
    return [(short, wing)] if error <= 0.05 else []


def quote_delta(spot: float, option: Strike, mid: float) -> float | None:
    """Infer absolute delta from mid using spot as the weekly forward proxy."""
    option_type, strike = option
    if spot <= 0 or strike <= 0:
        return None
    sign = 1 if option_type == "CE" else -1
    if not max(0.0, sign * (spot - strike)) < mid < (spot if sign > 0 else strike):
        return None
    log_moneyness = log(spot / strike)
    low, high = 0.0, 8.0
    for _ in range(36):
        vol = (low + high) / 2
        d1 = log_moneyness / vol + vol / 2
        d2 = d1 - vol
        delta = 0.5 * erfc(-sign * d1 / sqrt(2))
        value = sign * (spot * delta - strike * 0.5 * erfc(-sign * d2 / sqrt(2)))
        if value < mid:
            low = vol
        else:
            high = vol
    return delta
