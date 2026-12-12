from datetime import date, datetime

from strategy.mcx_spreads.signals import (
    compute_ema20_signal,
    is_mcx_session_open,
    resolve_goldm_contracts,
    solve_credit_spread_strikes,
    validate_spread_liquidity,
)


def test_solve_credit_spread_strikes_both_directions() -> None:
    short_pe, long_pe = solve_credit_spread_strikes(129056.0, "PE", strike_step=500.0)
    assert (short_pe, long_pe) == (128000.0, 124000.0)

    short_ce, long_ce = solve_credit_spread_strikes(129056.0, "CE", strike_step=500.0)
    assert (short_ce, long_ce) == (130500.0, 134000.0)


def test_compute_ema20_signal_bull_bear_and_flat() -> None:
    rising = [120000.0 + i * 200.0 for i in range(30)]
    sig_b, ema_now, ema_prev = compute_ema20_signal(rising, live_spot=127000.0)
    assert sig_b == "BULL"
    assert ema_now > ema_prev

    falling = [130000.0 - i * 200.0 for i in range(30)]
    sig_s, _, _ = compute_ema20_signal(falling, live_spot=123000.0)
    assert sig_s == "BEAR"

    # Insufficient history or flat EMA -> None
    sig_short, _, _ = compute_ema20_signal([125000.0] * 10, live_spot=125500.0)
    assert sig_short is None
    sig_flat, _, _ = compute_ema20_signal([125000.0] * 25, live_spot=125000.0)
    assert sig_flat is None


def test_resolve_goldm_contracts_picks_next_fut_gte_opt_expiry() -> None:
    instruments = [
        {
            "name": "GOLDM",
            "instrument_type": "CE",
            "expiry": date(2026, 12, 29),
            "tradingsymbol": "GOLDM26DEC129000CE",
            "strike": 129000.0,
            "instrument_token": 1,
        },
        {
            "name": "GOLDM",
            "instrument_type": "FUT",
            "expiry": date(2026, 12, 5),
            "tradingsymbol": "GOLDM26DECFUT",
            "strike": 0.0,
            "instrument_token": 2,
        },
        {
            "name": "GOLDM",
            "instrument_type": "FUT",
            "expiry": date(2027, 1, 5),
            "tradingsymbol": "GOLDM27JANFUT",
            "strike": 0.0,
            "instrument_token": 3,
        },
    ]
    pair = resolve_goldm_contracts(instruments, "GOLDM", today=date(2026, 12, 21), dte_min=4, dte_max=10)
    assert pair is not None
    assert pair.opt_expiry == date(2026, 12, 29)
    assert pair.fut_symbol == "MCX:GOLDM27JANFUT"
    assert pair.fut_expiry == date(2027, 1, 5)

    assert resolve_goldm_contracts(instruments, "GOLDM", today=date(2026, 12, 10), dte_min=4, dte_max=10) is None


def test_validate_spread_liquidity_checks_spread_oi_and_credit() -> None:
    good_short = {"oi": 2000, "depth": {"buy": [{"price": 2988.5}], "sell": [{"price": 2996.0}]}}
    good_long = {"oi": 1800, "depth": {"buy": [{"price": 1648.5}], "sell": [{"price": 1654.0}]}}
    ok, _, credit = validate_spread_liquidity(
        good_short,
        good_long,
        max_spread_pct=0.015,
        min_oi=100,
        wing_width=4000.0,
        min_credit_width_ratio=0.05,
        min_credit_abs=10.0,
    )
    assert ok is True
    assert credit == 2988.5 - 1654.0

    thin_long = {"oi": 20, "depth": {"buy": [{"price": 1600.0}], "sell": [{"price": 1700.0}]}}
    ok2, reason2, _ = validate_spread_liquidity(good_short, thin_long, 0.015, 100, 4000.0, 0.05, 10.0)
    assert ok2 is False
    assert "OI" in reason2 or "spread" in reason2.lower()


def test_is_mcx_session_open_hours_and_weekends() -> None:
    assert is_mcx_session_open(datetime(2026, 12, 10, 18, 30))[0] is True
    assert is_mcx_session_open(datetime(2026, 12, 10, 8, 30))[0] is False
    assert is_mcx_session_open(datetime(2026, 12, 12, 18, 30))[0] is False
    # May 1 evening session is open on MCX; Good Friday is closed
    assert is_mcx_session_open(datetime(2026, 5, 1, 18, 30))[0] is True
    assert is_mcx_session_open(datetime(2026, 4, 3, 18, 30))[0] is False
    # Winter (US EST) closes 23:55 IST; summer (US EDT) closes 23:30 IST
    assert is_mcx_session_open(datetime(2026, 12, 10, 23, 45))[0] is True
    assert is_mcx_session_open(datetime(2026, 7, 10, 23, 45))[0] is False


def test_coerce_date_and_backtest_specs() -> None:
    from strategy.mcx_spreads.backtest_helpers import MCX_MINI_CONFIGS
    from strategy.mcx_spreads.signals import _coerce_date

    assert _coerce_date("") is None
    assert _coerce_date("not-a-date") is None
    assert MCX_MINI_CONFIGS["GOLDM"].spec.tick_size == 0.50
    assert MCX_MINI_CONFIGS["SILVERM"].spec.strike_step == 1000.0
    assert MCX_MINI_CONFIGS["SILVERM"].spec.tick_size == 0.50
