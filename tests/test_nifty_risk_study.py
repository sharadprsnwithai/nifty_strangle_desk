from datetime import date, datetime
from zoneinfo import ZoneInfo

from scripts.compare_nifty_risk import book_quote
from strategy.costs import calculate_trade_costs
from strategy.nifty_risk_study import Quote, RiskStudy, select_delta_pair

DAY = date(2026, 6, 1)
SHORT = ("CE", 24100)
WING = ("CE", 24300)


def test_spread_requires_wing_and_checks_currency_risk_before_entry():
    study = RiskStudy(DAY, 65, risk_budget=8_000)
    now = datetime(2026, 6, 1, 10)
    short_quote = Quote(60, 61, 65, 65)
    illiquid_wing = Quote(8, 9, 64, 65)
    study.step(now, 24000, SHORT, (), None,
               lambda _: {SHORT: short_quote, WING: illiquid_wing})
    assert study.variants["orb_baseline"].status == "OPEN"
    assert study.variants["orb_spread"].status == "SKIPPED_QUOTE"

    study = RiskStudy(DAY, 65, risk_budget=8_000)
    study.step(now, 24000, SHORT, (), None,
               lambda _: {SHORT: short_quote, WING: Quote(8, 9, 65, 65)})
    hedged = study.variants["orb_spread"]
    assert hedged.max_payoff_loss == (200 - (60 - 9)) * 65
    assert hedged.status == "SKIPPED_BUDGET"


def test_spread_closes_both_at_executable_prices_and_uses_sale_side_stt():
    study = RiskStudy(DAY, 65)
    study.step(datetime(2026, 6, 1, 10), 24000, SHORT, (), None,
               lambda _: {SHORT: Quote(60, 61, 65, 65), WING: Quote(8, 9, 65, 65)})
    at_close = datetime(2026, 6, 1, 15, 10)
    study.step(at_close, 24000, None, (), None, lambda _: {SHORT: Quote(20, 21, 65, 65)})
    assert study.result()["orb_spread"]["net_pnl"] is None
    study.step(at_close, 24000, None, (), None,
               lambda _: {SHORT: Quote(20, 21, 65, 65), WING: Quote(3, 4, 65, 65)})
    result = study.result()["orb_spread"]
    short = calculate_trade_costs(60, 21, 65, 0, trade_date=DAY)
    long = calculate_trade_costs(3, 9, 65, 0, trade_date=DAY)
    assert result["net_pnl"] == round(short["net_pnl"] + long["net_pnl"], 2)
    assert short["stt"] == 5.85


def test_spread_keeps_stop_armed_while_wing_quote_is_unavailable():
    study = RiskStudy(DAY, 65)
    study.step(datetime(2026, 6, 1, 10), 24000, SHORT, (), None,
               lambda _: {SHORT: Quote(60, 61, 65, 65), WING: Quote(8, 9, 65, 65)})
    study.step(datetime(2026, 6, 1, 10, 5), 24000, None, (), None,
               lambda _: {SHORT: Quote(94, 95, 65, 65)})
    assert study.result()["orb_spread"]["net_pnl"] is None
    study.step(datetime(2026, 6, 1, 10, 10), 24000, None, (), None,
               lambda _: {SHORT: Quote(62, 63, 65, 65), WING: Quote(8, 9, 65, 65)})
    assert study.result()["orb_spread"]["status"] == "CLOSED"


def test_baseline_roll_keeps_hedged_and_no_roll_comparisons_separate():
    study = RiskStudy(DAY, 65)
    put = ("PE", 23900)
    atm_call = ("CE", 24000)
    study.step(datetime(2026, 6, 1, 10), 24000, None, (SHORT, put), 0.7,
               lambda _: {SHORT: Quote(60, 61, 65, 65), put: Quote(150, 151, 65, 65)})
    study.step(datetime(2026, 6, 1, 10, 5), 24000, None, (), None,
               lambda _: {SHORT: Quote(9, 10, 65, 65), put: Quote(209, 210, 65, 65),
                           atm_call: Quote(22, 23, 65, 65)})
    assert study.variants["strangle_baseline"].rolled
    assert not study.variants["strangle_no_roll"].rolled
    assert study.variants["strangle_hedged_filtered"].status == "SKIPPED_RANGE"


def test_kite_book_rejects_stale_quote():
    now = datetime(2026, 6, 1, 10, 0, 20, tzinfo=ZoneInfo("Asia/Kolkata"))
    quote = {"timestamp": datetime(2026, 6, 1, 10), "depth": {
        "buy": [{"price": 40, "quantity": 65}], "sell": [{"price": 41, "quantity": 130}],
    }}
    assert book_quote(quote, now) is None
    quote["timestamp"] = datetime(2026, 6, 1, 10, 0, 10)
    assert book_quote(quote, now) == Quote(40, 41, 65, 130)


def test_delta_selection_requires_executable_positive_credit():
    assert select_delta_pair([(SHORT, WING)], {SHORT: Quote(10, 11, 65, 65),
                                                WING: Quote(11, 12, 65, 65)}, 24000, 0.2) == []
    assert select_delta_pair([(SHORT, WING)], {SHORT: Quote(10, 11, 65, 65),
                                                WING: Quote(1, 2, 65, 65)}, 24000, 0.2) == [(SHORT, WING)]
