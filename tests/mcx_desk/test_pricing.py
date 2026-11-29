import math
from strategy.mcx_desk.pricing import (
    black76_price,
    black76_abs_delta,
    solve_implied_vol,
    expected_move,
)


def test_black76_roundtrip_abs_delta_and_expected_move():
    f, k, t, iv, r = 6000.0, 6200.0, 15 / 365.0, 0.35, 0.065
    price = black76_price(f, k, t, iv, "CE", r=r)
    solved = solve_implied_vol(price, f, k, t, "CE", r=r, tick_size=0.1)
    assert solved is not None
    assert math.isclose(solved, iv, rel_tol=1e-3)

    call_delta = black76_abs_delta(f, k, t, iv, "CE", r=r)
    put_delta = black76_abs_delta(f, 5800.0, t, iv, "PE", r=r)
    assert 0.15 < call_delta < 0.45
    assert 0.15 < put_delta < 0.45  # always positive

    em = expected_move(6000.0, 0.30, 1.0)
    assert math.isclose(em, 6000.0 * 0.30 * math.sqrt(1.0 / 365.0), rel_tol=1e-6)


def test_solve_iv_rejects_arbitrage_and_sub_min_tick_premium():
    # Arbitrage violation
    assert solve_implied_vol(10.0, 6200.0, 6000.0, 10 / 365.0, "CE", tick_size=0.1) is None
    # Sub-min-tick premium (0.2 < 3 * 0.1)
    assert solve_implied_vol(0.2, 6000.0, 7500.0, 10 / 365.0, "CE", tick_size=0.1, min_ticks=3) is None
