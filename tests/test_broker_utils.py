"""Tests for strategy/broker_utils.py shared long/short broker reconciliation helpers."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from kiteconnect.exceptions import TokenException

from strategy.broker_utils import (
    get_broker_net_long,
    get_broker_net_position,
    get_broker_net_short,
    reconcile_pre_exit_long,
    reconcile_pre_exit_position,
    reconcile_pre_exit_short,
)


def _mock_kite(net_rows):
    return SimpleNamespace(positions=lambda: {"net": net_rows})


def test_get_broker_net_long_returns_positive_qty_and_weighted_avg():
    kite = _mock_kite(
        [
            {"tradingsymbol": "TATAMOTORS26DEC740CE", "quantity": 550, "average_price": 42.0},
            {"tradingsymbol": "TATAMOTORS26DEC740CE", "quantity": 550, "average_price": 46.0},
        ]
    )
    qty, avg = get_broker_net_long(kite, "NFO:TATAMOTORS26DEC740CE")
    assert qty == 1100
    assert avg == pytest.approx(44.0)


def test_get_broker_net_long_returns_zero_when_flat_or_short():
    kite = _mock_kite([{"tradingsymbol": "TATAMOTORS26DEC740CE", "quantity": -550, "average_price": 42.0}])
    assert get_broker_net_long(kite, "NFO:TATAMOTORS26DEC740CE") == (0, 0.0)


def test_reconcile_pre_exit_long_handles_flat_partial_and_full():
    flat_kite = _mock_kite([{"tradingsymbol": "ABC", "quantity": 0}])
    assert reconcile_pre_exit_long(flat_kite, "NFO:ABC", 550, label="BUYER") == (True, 0)

    partial_kite = _mock_kite([{"tradingsymbol": "ABC", "quantity": 275, "average_price": 10.0}])
    assert reconcile_pre_exit_long(partial_kite, "NFO:ABC", 550, label="BUYER") == (False, 275)

    full_kite = _mock_kite([{"tradingsymbol": "ABC", "quantity": 550, "average_price": 10.0}])
    assert reconcile_pre_exit_long(full_kite, "NFO:ABC", 550, label="BUYER") == (False, 550)


def test_short_wrappers_remain_unchanged():
    kite = _mock_kite([{"tradingsymbol": "NIFTY26DEC24000CE", "quantity": -65, "average_price": 120.0}])
    assert get_broker_net_short(kite, "NFO:NIFTY26DEC24000CE") == (65, 120.0)
    assert reconcile_pre_exit_short(kite, "NFO:NIFTY26DEC24000CE", 130) == (False, 65)


def test_get_broker_net_position_invalid_side_raises():
    kite = _mock_kite([])
    with pytest.raises(ValueError, match="Invalid side"):
        get_broker_net_position(kite, "NFO:ABC", side="INVALID")


def test_reconcile_pre_exit_position_invalid_side_raises():
    kite = _mock_kite([])
    with pytest.raises(ValueError, match="Invalid side"):
        reconcile_pre_exit_position(kite, "NFO:ABC", 100, side="INVALID")


def test_reconcile_pre_exit_position_propagates_token_error():
    def _raise_token():
        raise TokenException("Token expired")

    kite = SimpleNamespace(positions=_raise_token)
    with pytest.raises(TokenException):
        reconcile_pre_exit_long(kite, "NFO:ABC", 100, label="BUYER")


def test_reconcile_pre_exit_position_falls_back_on_non_token_error():
    def _raise_network():
        raise RuntimeError("transient timeout")

    kite = SimpleNamespace(positions=_raise_network)
    assert reconcile_pre_exit_long(kite, "NFO:ABC", 100, label="BUYER") == (False, 100)
    assert reconcile_pre_exit_position(None, "NFO:ABC", 100, side="LONG") == (False, 100)


def test_get_broker_net_position_nets_opposite_rows_and_filters_other_symbols():
    kite = _mock_kite(
        [
            {"tradingsymbol": "ABC", "quantity": 550, "average_price": 40.0},
            {"tradingsymbol": "ABC", "quantity": -200, "average_price": 50.0},
            {"tradingsymbol": "OTHER", "quantity": 999, "average_price": 10.0},
        ]
    )
    assert get_broker_net_long(kite, "NFO:ABC") == (350, pytest.approx(40.0))
    assert get_broker_net_short(kite, "NFO:ABC") == (0, 0.0)
    assert reconcile_pre_exit_short(kite, "NFO:ABC", 100) == (True, 0)
    assert reconcile_pre_exit_long(kite, "NFO:ABC", 500) == (False, 350)


def test_reconcile_pre_exit_empty_net_list_does_not_skip_exit():
    empty_net_kite = _mock_kite([])
    assert reconcile_pre_exit_short(empty_net_kite, "NFO:ABC", 130, label="ORB") == (False, 130)
    assert reconcile_pre_exit_long(empty_net_kite, "NFO:ABC", 550, label="MCX") == (False, 550)


def test_product_filter_isolates_mis_from_nrml_and_allows_missing_product():
    from strategy.broker_utils import apply_cumulative_fill, compute_net_position_from_rows
    from strategy.option_chain import get_active_nifty_180_buyer_symbols

    rows = [
        {"tradingsymbol": "NIFTY26DEC24000CE", "product": "NRML", "quantity": -650, "average_price": 175.0},
        {"tradingsymbol": "NIFTY26DEC24000CE", "product": "MIS", "quantity": 650, "average_price": 182.0},
        {"tradingsymbol": "LEGACY_SYM", "quantity": 65, "average_price": 50.0},
    ]
    assert compute_net_position_from_rows(rows, "NFO:NIFTY26DEC24000CE", side="LONG", product="MIS") == (650, 182.0)
    assert compute_net_position_from_rows(rows, "NFO:NIFTY26DEC24000CE", side="LONG", product=None) == (0, 0.0)
    assert compute_net_position_from_rows(rows, "NFO:LEGACY_SYM", side="LONG", product="MIS") == (65, 50.0)

    kite_mis = _mock_kite(rows)
    assert get_broker_net_long(kite_mis, "NFO:NIFTY26DEC24000CE", product="MIS") == (650, 182.0)
    assert get_broker_net_short(kite_mis, "NFO:NIFTY26DEC24000CE", product="NRML") == (650, 175.0)
    assert reconcile_pre_exit_long(kite_mis, "NFO:NIFTY26DEC24000CE", 650, product="MIS") == (False, 650)
    assert reconcile_pre_exit_short(kite_mis, "NFO:NIFTY26DEC24000CE", 650, product="NRML") == (False, 650)
    assert reconcile_pre_exit_long(kite_mis, "NFO:NIFTY26DEC24000CE", 650, product="NRML") == (True, 0)

    tot, avg, delta = apply_cumulative_fill(0, 0.0, 325, 190.0, fallback_px=185.0, remaining_open_qty=650)
    assert (tot, delta) == (325, 325)
    assert avg == pytest.approx(190.0)
    assert callable(get_active_nifty_180_buyer_symbols)


def test_apply_cumulative_fill_across_retries_and_capping():
    from strategy.broker_utils import apply_cumulative_fill

    # Initial partial fill of 200 @ 180.0
    tot1, avg1, d1 = apply_cumulative_fill(0, 0.0, 200, 180.0, remaining_open_qty=650)
    assert (tot1, avg1, d1) == (200, 180.0, 200)

    # Same order advances cumulatively to 325 @ 182.0 (already_recorded=200 @ 180.0)
    tot2, avg2, d2 = apply_cumulative_fill(
        tot1, avg1, 325, 182.0, already_recorded_qty=200, already_recorded_px=180.0, remaining_open_qty=450
    )
    assert (tot2, avg2, d2) == (325, 182.0, 125)

    # Prior order was cancelled/timed out with 325 filled; new retry order fills 325 @ 190.0
    tot3, avg3, d3 = apply_cumulative_fill(
        tot2, avg2, 325, 190.0, already_recorded_qty=0, remaining_open_qty=325
    )
    assert (tot3, d3) == (650, 325)
    assert avg3 == pytest.approx(186.0)

    # Zero new fill when already recorded > 0 and order_total_filled == 0 preserves prior
    tot4, avg4, d4 = apply_cumulative_fill(200, 180.0, 0, 0.0, already_recorded_qty=200, already_recorded_px=180.0)
    assert (tot4, avg4, d4) == (200, 180.0, 0)

    # Caps overflow above remaining_open_qty
    tot5, avg5, d5 = apply_cumulative_fill(500, 100.0, 300, 120.0, already_recorded_qty=0, remaining_open_qty=150)
    assert (tot5, d5) == (650, 150)
    assert avg5 == pytest.approx((500 * 100.0 + 150 * 120.0) / 650)


def test_apply_cumulative_fill_guards_stale_poll_and_zeros_base_val():
    from strategy.broker_utils import apply_cumulative_fill

    # Stale poll where 0 < ord_q < rec_q must never back out already-recorded fills
    tot_stale, avg_stale, d_stale = apply_cumulative_fill(
        325,
        185.0,
        200,
        180.0,
        already_recorded_qty=325,
        already_recorded_px=185.0,
        remaining_open_qty=325,
    )
    assert (tot_stale, avg_stale, d_stale) == (325, 185.0, 0)

    # Stale poll with base_qty > 0 and 0 < ord_q < rec_q also preserves prior_q without backing out
    tot_stale2, avg_stale2, d_stale2 = apply_cumulative_fill(
        400,
        185.0,
        150,
        180.0,
        already_recorded_qty=200,
        already_recorded_px=185.0,
        remaining_open_qty=250,
    )
    assert (tot_stale2, avg_stale2, d_stale2) == (400, 185.0, 0)

    # When prior_q == rec_q (base_qty == 0), base_val is explicitly 0.0 (no rounding drift leaked)
    tot_exact, avg_exact, d_exact = apply_cumulative_fill(
        3,
        100.3334,
        6,
        105.0,
        already_recorded_qty=3,
        already_recorded_px=100.3330,
        remaining_open_qty=10,
    )
    assert (tot_exact, d_exact) == (6, 3)
    assert avg_exact == 105.0


def test_get_active_nifty_180_buyer_symbols_filters_status_and_date(tmp_path):
    import json
    from strategy.option_chain import get_active_nifty_180_buyer_symbols

    (tmp_path / "nifty_180_buyer_state.json").write_text(
        json.dumps({
            "date": "2026-12-25",
            "status": "OPEN",
            "position": {"symbol": "NFO:NIFTY26DEC24000CE"},
        }),
        encoding="utf-8",
    )
    (tmp_path / "nifty_180_buyer_paper_state.json").write_text(
        json.dumps({
            "date": "2026-12-25",
            "status": "ENTERING",
            "position": {"symbol": "NIFTY26DEC24100PE"},
        }),
        encoding="utf-8",
    )
    assert get_active_nifty_180_buyer_symbols(tmp_path, today_str="2026-12-25") == {
        "NIFTY26DEC24000CE",
        "NIFTY26DEC24100PE",
    }
    assert get_active_nifty_180_buyer_symbols(tmp_path, today_str="2026-12-26") == set()

    (tmp_path / "nifty_180_buyer_state.json").write_text(
        json.dumps({
            "date": "2026-12-25",
            "status": "CLOSED",
            "position": {"symbol": "NFO:NIFTY26DEC24000CE"},
        }),
        encoding="utf-8",
    )
    (tmp_path / "nifty_180_buyer_paper_state.json").write_text(
        json.dumps({
            "date": "2026-12-25",
            "status": "EXITING",
            "position": {"symbol": "NFO:NIFTY26DEC24200CE"},
        }),
        encoding="utf-8",
    )
    assert get_active_nifty_180_buyer_symbols(tmp_path, today_str="2026-12-25") == {
        "NIFTY26DEC24200CE",
    }


def test_orb_enter_position_excludes_nifty_180_buyer_symbol(tmp_path):
    import json
    from datetime import datetime, time, timedelta
    from strategy.orb_option_seller_desk import OrbOptionSellerDesk
    from strategy.order_manager import OrderManager

    today = datetime.now().date()
    expiry = today + timedelta(days=5)
    (tmp_path / "nifty_180_buyer_state.json").write_text(
        json.dumps({
            "date": today.strftime("%Y-%m-%d"),
            "status": "OPEN",
            "position": {"symbol": "NFO:NIFTY25050PE"},
        }),
        encoding="utf-8",
    )
    instruments = [
        {
            "name": "NIFTY",
            "instrument_type": "PE",
            "strike": 25000.0,
            "expiry": expiry,
            "tradingsymbol": "NIFTY25000PE",
            "lot_size": 65,
        },
        {
            "name": "NIFTY",
            "instrument_type": "PE",
            "strike": 25050.0,
            "expiry": expiry,
            "tradingsymbol": "NIFTY25050PE",
            "lot_size": 65,
        },
    ]
    fake_kite = SimpleNamespace(
        ltp=lambda syms: {s: {"last_price": 100.0} for s in syms},
        positions=lambda: {"net": []},
    )
    desk = OrbOptionSellerDesk(
        OrderManager(mode="PAPER"),
        state_file=tmp_path / "orb_state.json",
        event_file=tmp_path / "no_events.json",
    )
    entered = desk.enter_position(
        fake_kite,
        instruments,
        signal={"direction": "BULL", "opt_type": "PE", "spot": 25055.0, "orb_high": 25050.0, "orb_low": 25000.0},
        now_dt=datetime.combine(today, time(9, 40, 5)),
    )
    assert entered is True
    assert desk.state["symbol"] == "NFO:NIFTY25000PE"


def test_matches_position_row_case_normalized_and_empty_symbol_guard():
    from strategy.broker_utils import compute_net_position_from_rows

    rows = [
        {"tradingsymbol": "NIFTY26DEC24000CE", "product": "MIS", "quantity": -650, "average_price": 175.0},
        {"tradingsymbol": "", "product": "MIS", "quantity": -130, "average_price": 50.0},
    ]
    assert compute_net_position_from_rows(rows, "nfo:nifty26dec24000ce", side="SHORT", product="MIS") == (650, 175.0)
    assert compute_net_position_from_rows(rows, "", side="SHORT", product="MIS") == (0, 0.0)
