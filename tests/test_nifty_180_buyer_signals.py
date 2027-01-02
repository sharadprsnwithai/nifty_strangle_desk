from __future__ import annotations

from datetime import date, datetime, time
from typing import Any, Dict, List, Tuple
from zoneinfo import ZoneInfo

import pytest

from strategy.nifty_180_buyer.models import (
    Long180Position,
    Nifty180BuyerConfig,
    WatchCandidate,
)
from strategy.nifty_180_buyer.signals import (
    compute_effective_exit_time,
    evaluate_0930_trigger,
    evaluate_breakeven_sl,
    evaluate_open_exit_reason,
    extract_leg_quote,
    resolve_spot_reference,
    select_0925_watch_candidates,
    select_buy_ref_price,
    select_exit_bid_price,
)


def _sample_chain(exp: date) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    rows = []
    for k, ce_ltp, pe_ltp in [
        (24400.0, 210.0, 120.0),
        (24450.0, 174.0, 148.0),
        (24500.0, 142.0, 176.0),
        (24550.0, 110.0, 215.0),
    ]:
        rows.append((k, f"NIFTY26DEC{int(k)}CE", "CE", ce_ltp))
        rows.append((k, f"NIFTY26DEC{int(k)}PE", "PE", pe_ltp))
    insts: List[Dict[str, Any]] = [
        {
            "name": "NIFTY",
            "instrument_type": itype,
            "tradingsymbol": tsym,
            "strike": k,
            "expiry": exp,
            "lot_size": 65,
            "tick_size": 0.05,
        }
        for k, tsym, itype, _ in rows
    ]
    quotes: Dict[str, Dict[str, Any]] = {
        f"NFO:{tsym}": {
            "last_price": px,
            "oi": 5000,
            "depth": {"buy": [{"price": px - 0.5}], "sell": [{"price": px}]},
        }
        for _, tsym, _, px in rows
    }
    return insts, quotes


def test_select_0925_watch_candidates_nearest_le_180_and_peer_outward_step() -> None:
    today = date(2026, 12, 24)  # 0-DTE allowed strictly
    insts, quotes = _sample_chain(today)
    next_exp = date(2026, 12, 31)
    insts_multi = insts + [
        {
            "name": "NIFTY",
            "instrument_type": "CE",
            "tradingsymbol": "NIFTY_NEXT_CE",
            "strike": 24450.0,
            "expiry": next_exp,
            "lot_size": 65,
            "tick_size": 0.05,
        }
    ]
    quotes["NFO:NIFTY_NEXT_CE"] = {
        "last_price": 179.0,
        "oi": 8000,
        "depth": {"buy": [{"price": 178.5}], "sell": [{"price": 179.0}]},
    }
    cfg = Nifty180BuyerConfig()
    ce, pe, msg = select_0925_watch_candidates(
        insts_multi,
        lambda syms: ({k: quotes[k] for k in syms if k in quotes}, {}),
        24480.0,
        today,
        cfg,
        "2026-12-24T09:25:01",
    )
    assert msg == "OK" and ce is not None and pe is not None
    assert ce.strike == 24450.0 and ce.watch_price == pytest.approx(174.0)
    assert ce.symbol == "NFO:NIFTY26DEC24450CE"
    assert ce.expiry == "2026-12-24"
    assert pe.strike == 24500.0 and pe.watch_price == pytest.approx(176.0)
    assert pe.symbol == "NFO:NIFTY26DEC24500PE"

    # Colliding ORB/Strangle symbols (bare or prefixed) step outward cleanly (legacy min_watch=0)
    ce2, pe2, msg2 = select_0925_watch_candidates(
        insts_multi,
        lambda syms: ({k: quotes[k] for k in syms if k in quotes}, {}),
        24480.0,
        today,
        Nifty180BuyerConfig(min_watch_price=0.0),
        "2026-12-24T09:25:01",
        excluded_symbols={"NIFTY26DEC24450CE", "NFO:NIFTY26DEC24500PE"},
    )
    assert msg2 == "OK"
    assert ce2 is not None and ce2.strike == 24500.0 and ce2.watch_price == pytest.approx(142.0)
    assert pe2 is not None and pe2.strike == 24450.0 and pe2.watch_price == pytest.approx(148.0)


def test_select_0925_skip_dte0_spread_oi_and_spoof_ask_filters() -> None:
    today = date(2026, 12, 24)
    next_exp = date(2026, 12, 31)
    insts, quotes = _sample_chain(today)

    # skip_dte0=True skips 0-DTE days even if next week exists
    insts_with_next = insts + [
        {
            "name": "NIFTY",
            "instrument_type": "CE",
            "tradingsymbol": "NIFTY31DEC24450CE",
            "strike": 24450.0,
            "expiry": next_exp,
            "lot_size": 65,
            "tick_size": 0.05,
        }
    ]
    cfg_skip = Nifty180BuyerConfig(skip_dte0=True)
    ce_s, pe_s, msg_s = select_0925_watch_candidates(
        insts_with_next,
        lambda syms: ({k: quotes[k] for k in syms if k in quotes}, {}),
        24480.0,
        today,
        cfg_skip,
        "2026-12-24T09:25:01",
    )
    assert ce_s is None and pe_s is None and msg_s == "SKIP_DTE0"

    # Non-0-DTE day with skip_dte0=True selects nearest expiry normally
    ce_n, pe_n, msg_n = select_0925_watch_candidates(
        insts_with_next,
        lambda syms: ({k: quotes[k] for k in syms if k in quotes}, {}),
        24480.0,
        date(2026, 12, 23),
        Nifty180BuyerConfig(skip_dte0=True),
        "2026-12-23T09:25:01",
    )
    assert msg_n == "OK"
    assert ce_n is not None and ce_n.expiry == "2026-12-24" and ce_n.strike == 24450.0
    assert pe_n is not None and pe_n.expiry == "2026-12-24" and pe_n.strike == 24500.0

    # Spread and OI filtering when configured (max_spread_pct > 0, min_oi > 0)
    # 24450CE has low OI (200 < 1000); 24500CE has wide spread (20%); 24550CE passes both.
    # 24500PE has spoofed ask > 2*LTP (400 vs 176) -> falls back to LTP 176.0!
    filtered_quotes: Dict[str, Dict[str, Any]] = {
        "NFO:NIFTY26DEC24450CE": {"last_price": 174.0, "oi": 200, "depth": {"buy": [{"price": 173.5}], "sell": [{"price": 174.0}]}},
        "NFO:NIFTY26DEC24500CE": {"last_price": 142.0, "oi": 5000, "depth": {"buy": [{"price": 120.0}], "sell": [{"price": 150.0}]}},
        "NFO:NIFTY26DEC24550CE": {"last_price": 110.0, "oi": 5000, "depth": {"buy": [{"price": 109.5}], "sell": [{"price": 110.0}]}},
        "NFO:NIFTY26DEC24500PE": {"last_price": 176.0, "oi": 5000, "depth": {"buy": [{"price": 175.0}], "sell": [{"price": 400.0}]}},
        "NFO:NIFTY26DEC24450PE": {"last_price": 148.0, "oi": 5000, "depth": {"buy": [{"price": 147.5}], "sell": [{"price": 148.0}]}},
    }
    cfg_liq = Nifty180BuyerConfig(min_oi=1000, max_spread_pct=0.05, min_watch_price=0.0)
    ce_f, pe_f, msg_f = select_0925_watch_candidates(
        insts,
        lambda syms: ({k: filtered_quotes[k] for k in syms if k in filtered_quotes}, {}),
        24480.0,
        today,
        cfg_liq,
        "2026-12-24T09:25:01",
    )
    assert msg_f == "OK"
    assert ce_f is not None and ce_f.strike == 24550.0 and ce_f.watch_price == pytest.approx(110.0)
    assert pe_f is not None and pe_f.strike == 24500.0 and pe_f.watch_price == pytest.approx(176.0)


def test_quote_guards_stale_depth_spoof_ask_and_exit_bid() -> None:
    # Stale depth > 1% falls back to LTP
    bid, ask, ltp, oi = extract_leg_quote(
        {"last_price": 220.0, "oi": 1234, "depth": {"buy": [{"price": 140.0}], "sell": [{"price": 250.0}]}},
        {"last_price": 185.0},
    )
    assert (bid, ask, ltp, oi) == (0.0, 0.0, 185.0, 1234)

    # Fresh depth <= 1% retains bid/ask
    bid2, ask2, ltp2, _ = extract_leg_quote(
        {"last_price": 185.5, "oi": 900, "depth": {"buy": [{"price": 185.0}], "sell": [{"price": 186.0}]}},
        {"last_price": 185.0},
    )
    assert (bid2, ask2, ltp2) == (185.0, 186.0, 185.5)

    # Spoofed ask (> 2.0 * ltp) falls back to ltp; normal ask wins; missing ask falls back to ltp
    assert select_buy_ref_price(174.0, 360.0, 175.0) == pytest.approx(175.0)
    assert select_buy_ref_price(174.0, 350.0, 175.0) == pytest.approx(350.0)
    assert select_buy_ref_price(174.0, 0.0, 175.0) == pytest.approx(175.0)

    # Exit bid prefers live bid if > 0 else ltp
    assert select_exit_bid_price(199.5, 200.0) == pytest.approx(199.5)
    assert select_exit_bid_price(0.0, 200.0) == pytest.approx(200.0)
    assert select_exit_bid_price(0.0, 0.0) == pytest.approx(0.0)


def test_evaluate_0930_trigger_tiebreak_gap_cap_and_exit_hierarchy() -> None:
    cfg = Nifty180BuyerConfig(
        require_open_dir=False,
        spot_momentum_minutes=0,
        opp_decay_max_ratio=0.0,
        exit_time=time(9, 45),
        hold_minutes=0,
    )
    w_ce = WatchCandidate("CE", "NFO:NIFTY_CE", 24450.0, "2026-12-24", 65, 0.05, 174.0, "09:25")
    w_pe = WatchCandidate("PE", "NFO:NIFTY_PE", 24500.0, "2026-12-24", 65, 0.05, 176.0, "09:25")

    # Both qualify (>180 & <=205) -> pick stronger leg (highest 09:30 price)
    both_q = {
        "NFO:NIFTY_CE": {"last_price": 186.0, "depth": {"buy": [{"price": 185.0}], "sell": [{"price": 186.5}]}},
        "NFO:NIFTY_PE": {"last_price": 182.0, "depth": {"buy": [{"price": 181.5}], "sell": [{"price": 182.5}]}},
    }
    win, px, reason = evaluate_0930_trigger(w_ce, w_pe, lambda s: (both_q, {}), cfg)
    assert win is w_ce and px == pytest.approx(186.5) and reason == "TRIGGER"

    # PE stronger than CE -> PE wins
    pe_strong = {
        "NFO:NIFTY_CE": {"last_price": 182.0, "depth": {"sell": [{"price": 182.5}]}},
        "NFO:NIFTY_PE": {"last_price": 191.0, "depth": {"sell": [{"price": 191.5}]}},
    }
    win_pe, px_pe, reason_pe = evaluate_0930_trigger(w_ce, w_pe, lambda s: (pe_strong, {}), cfg)
    assert win_pe is w_pe and px_pe == pytest.approx(191.5) and reason_pe == "TRIGGER"

    # Exact equal tie -> deterministic CE tie-break
    tie_q = {
        "NFO:NIFTY_CE": {"last_price": 185.0, "depth": {"sell": [{"price": 185.0}]}},
        "NFO:NIFTY_PE": {"last_price": 185.0, "depth": {"sell": [{"price": 185.0}]}},
    }
    win_tie, px_tie, _ = evaluate_0930_trigger(w_ce, w_pe, lambda s: (tie_q, {}), cfg)
    assert win_tie is w_ce and px_tie == pytest.approx(185.0)

    # Exact 180.0 does not qualify; exact 205.0 qualifies
    boundary_q = {
        "NFO:NIFTY_CE": {"last_price": 180.0, "depth": {"sell": [{"price": 180.0}]}},
        "NFO:NIFTY_PE": {"last_price": 205.0, "depth": {"sell": [{"price": 205.0}]}},
    }
    win_b, px_b, _ = evaluate_0930_trigger(w_ce, w_pe, lambda s: (boundary_q, {}), cfg)
    assert win_b is w_pe and px_b == pytest.approx(205.0)

    # Price gap > 205 rejected cleanly
    gap_q = {
        "NFO:NIFTY_CE": {"last_price": 212.0, "depth": {"sell": [{"price": 213.0}]}},
        "NFO:NIFTY_PE": {"last_price": 175.0, "depth": {"sell": [{"price": 175.5}]}},
    }
    win_g, _, reason_g = evaluate_0930_trigger(w_ce, w_pe, lambda s: (gap_q, {}), cfg)
    assert win_g is None and ("205" in reason_g or "NONE" in reason_g)

    # Spoofed ask at 09:30 falls back to LTP and qualifies if 180 < ltp <= 205
    spoof_q = {
        "NFO:NIFTY_CE": {"last_price": 189.0, "depth": {"buy": [{"price": 188.0}], "sell": [{"price": 450.0}]}},
        "NFO:NIFTY_PE": {"last_price": 172.0, "depth": {"sell": [{"price": 172.5}]}},
    }
    win_sp, px_sp, reason_sp = evaluate_0930_trigger(w_ce, w_pe, lambda s: (spoof_q, {}), cfg)
    assert win_sp is w_ce and px_sp == pytest.approx(189.0) and reason_sp == "TRIGGER"

    # Exit hierarchy: TIME_EXIT -> SL_HIT -> TP_HIT (and WatchCandidate -> Long180Position mapping)
    pos = Long180Position(
        symbol=win_sp.symbol,
        opt_type=win_sp.side,
        strike=win_sp.strike,
        expiry=win_sp.expiry,
        lots=cfg.lots,
        lot_size=win_sp.lot_size,
        tick_size=win_sp.tick_size,
        target_qty=cfg.lots * win_sp.lot_size,
        filled_qty=cfg.lots * win_sp.lot_size,
        entry_price=185.0,
        sl_price=185.0 - cfg.sl_points,
        tp_price=185.0 + cfg.tp_points,
        watch_price=win_sp.watch_price,
        trigger_price=px_sp,
    )
    ist = ZoneInfo("Asia/Kolkata")
    assert evaluate_open_exit_reason(pos, 160.0, datetime(2026, 12, 24, 9, 45, 0, tzinfo=ist), cfg) == "TIME_EXIT"
    assert evaluate_open_exit_reason(pos, 180.0, datetime(2026, 12, 24, 9, 45, 0), cfg) == "TIME_EXIT"
    assert evaluate_open_exit_reason(pos, 165.0, datetime(2026, 12, 24, 9, 36, 0), cfg) == "SL_HIT"
    assert evaluate_open_exit_reason(pos, 225.0, datetime(2026, 12, 24, 9, 36, 0), cfg) == "TP_HIT"
    assert evaluate_open_exit_reason(pos, 0.0, datetime(2026, 12, 24, 9, 36, 0), cfg) == ""
    assert evaluate_open_exit_reason(pos, 190.0, datetime(2026, 12, 24, 9, 36, 0), cfg) == ""


def test_select_0925_edge_cases_tiebreak_and_empty_triggers() -> None:
    today = date(2026, 12, 24)
    cfg = Nifty180BuyerConfig(scan_strikes_each_side=1)

    ce0, pe0, msg0 = select_0925_watch_candidates([], lambda s: ({}, {}), 24480.0, today, cfg, "2026-12-24T09:25:01")
    assert ce0 is None and pe0 is None and msg0 == "NO_UPCOMING_EXPIRY"

    insts_str = [
        {"name": "NIFTY", "instrument_type": "CE", "tradingsymbol": "NIFTY26DEC24450CE", "strike": 24450.0, "expiry": "2026-12-24", "lot_size": 65, "tick_size": 0.05},
        {"name": "NIFTY", "instrument_type": "CE", "tradingsymbol": "NIFTY26DEC24500CE", "strike": 24500.0, "expiry": "2026-12-24", "lot_size": 65, "tick_size": 0.05},
        {"name": "NIFTY", "instrument_type": "CE", "tradingsymbol": "NIFTY26DEC24600CE", "strike": 24600.0, "expiry": "2026-12-24", "lot_size": 65, "tick_size": 0.05},
    ]
    ce_bad, pe_bad, msg_bad = select_0925_watch_candidates(insts_str, lambda s: ({}, {}), 0.0, today, cfg, "2026-12-24T09:25:01")
    assert ce_bad is None and pe_bad is None and msg_bad == "INVALID_SPOT"

    # Equal buy_ref (175.0) breaks tie by abs(strike - 24490.0) -> 24500 wins; 24600 outside +-50 window
    tie_quotes = {
        "NFO:NIFTY26DEC24450CE": {"last_price": 175.0, "oi": 5000},
        "NFO:NIFTY26DEC24500CE": {"last_price": 175.0, "oi": 5000},
        "NFO:NIFTY26DEC24600CE": {"last_price": 179.0, "oi": 5000},
    }
    ce_tie, pe_tie, msg_tie = select_0925_watch_candidates(
        insts_str,
        lambda syms: ({k: tie_quotes[k] for k in syms if k in tie_quotes}, {}),
        24490.0,
        today,
        cfg,
        "2026-12-24T09:25:01",
    )
    assert msg_tie == "OK" and ce_tie is not None and pe_tie is None
    assert ce_tie.strike == 24500.0 and ce_tie.watch_price == pytest.approx(175.0)

    win_empty, px_empty, reason_empty = evaluate_0930_trigger(None, None, lambda s: ({}, {}), cfg)
    assert win_empty is None and px_empty == 0.0 and "NONE_ELIGIBLE" in reason_empty


def test_extract_leg_quote_guards_crossed_book_zero_q_ltp_nan_and_dynamic_lot_size() -> None:
    from strategy.nifty_180_buyer.signals import _safe_float, _safe_int

    # Crossed book (bid > ask > 0) invalidates depth
    bid_x, ask_x, ltp_x, oi_x = extract_leg_quote(
        {"last_price": 185.0, "oi": 500, "depth": {"buy": [{"price": 190.0}], "sell": [{"price": 184.0}]}},
        {"last_price": 185.0},
    )
    assert (bid_x, ask_x, ltp_x, oi_x) == (0.0, 0.0, 185.0, 500)

    # q_ltp == 0 with ltp_fallback > 0 invalidates stale depth
    bid_z, ask_z, ltp_z, oi_z = extract_leg_quote(
        {"last_price": 0.0, "oi": 700, "depth": {"buy": [{"price": 170.0}], "sell": [{"price": 171.0}]}},
        {"last_price": 185.0},
    )
    assert (bid_z, ask_z, ltp_z, oi_z) == (0.0, 0.0, 185.0, 700)

    # NaN, inf, and malformed strings fall back safely without raising
    assert _safe_float("NaN", 1.5) == 1.5
    assert _safe_float(float("inf"), 2.5) == 2.5
    assert _safe_float("bad_float", 3.5) == 3.5
    assert _safe_int(float("nan"), 7) == 7
    assert _safe_int(float("inf"), 8) == 8
    assert _safe_int("bad_int", 9) == 9

    bid_n, ask_n, ltp_n, oi_n = extract_leg_quote(
        {
            "last_price": "NaN",
            "oi": "bad",
            "depth": {"buy": [{"price": float("inf")}], "sell": [{"price": "bad"}]},
        },
        {"last_price": "182.5"},
    )
    assert (bid_n, ask_n, ltp_n, oi_n) == (0.0, 0.0, 182.5, 0)

    # Dynamic non-65 lot_size (75) vs missing/malformed lot_size fallback (65)
    today = date(2026, 12, 24)
    insts = [
        {
            "name": "NIFTY",
            "instrument_type": "CE",
            "tradingsymbol": "NIFTY26DEC24450CE",
            "strike": 24450.0,
            "expiry": today,
            "lot_size": 75,
            "tick_size": 0.05,
        },
        {
            "name": "NIFTY",
            "instrument_type": "PE",
            "tradingsymbol": "NIFTY26DEC24500PE",
            "strike": 24500.0,
            "expiry": today,
            "lot_size": "NaN",
            "tick_size": 0.05,
        },
    ]
    quotes = {
        "NFO:NIFTY26DEC24450CE": {"last_price": 175.0, "oi": 5000},
        "NFO:NIFTY26DEC24500PE": {"last_price": 176.0, "oi": 5000},
    }
    ce, pe, msg = select_0925_watch_candidates(
        insts,
        lambda syms: ({k: quotes[k] for k in syms if k in quotes}, {}),
        24480.0,
        today,
        Nifty180BuyerConfig(),
        "2026-12-24T09:25:01",
    )
    assert msg == "OK"
    assert ce is not None and ce.lot_size == 75
    assert pe is not None and pe.lot_size == 65


def test_u3b_open_dir_filter_rolling_exit_and_breakeven_ratchet() -> None:
    cfg = Nifty180BuyerConfig(spot_momentum_minutes=0, opp_decay_max_ratio=0.0)  # isolate U3b open-dir/BE rules
    w_ce = WatchCandidate("CE", "NFO:NIFTY_CE", 24450.0, "2026-12-24", 65, 0.05, 174.0, "09:25")
    w_pe = WatchCandidate("PE", "NFO:NIFTY_PE", 24500.0, "2026-12-24", 65, 0.05, 176.0, "09:25")
    both_q = {
        "NFO:NIFTY_CE": {"last_price": 184.0, "depth": {"sell": [{"price": 184.5}]}},
        "NFO:NIFTY_PE": {"last_price": 192.0, "depth": {"sell": [{"price": 192.5}]}},
    }

    # Missing spot_open fails closed when require_open_dir=True
    win_no_open, _, r_no_open = evaluate_0930_trigger(w_ce, w_pe, lambda _s: (both_q, {}), cfg, spot_ltp=24520.0, spot_open=0.0)
    assert win_no_open is None and "unavailable" in r_no_open

    # Spot above open blocks stronger PE and picks CE
    win_bull, px_bull, _ = evaluate_0930_trigger(w_ce, w_pe, lambda _s: (both_q, {}), cfg, spot_ltp=24520.0, spot_open=24490.0)
    assert win_bull is w_ce and px_bull == pytest.approx(184.5)

    # Flat spot == open rejects both CE and PE
    win_flat, _, r_flat = evaluate_0930_trigger(w_ce, w_pe, lambda _s: (both_q, {}), cfg, spot_ltp=24500.0, spot_open=24500.0)
    assert win_flat is None and "open" in r_flat

    # Spot below open allows PE
    win_bear, px_bear, _ = evaluate_0930_trigger(w_ce, w_pe, lambda _s: (both_q, {}), cfg, spot_ltp=24460.0, spot_open=24500.0)
    assert win_bear is w_pe and px_bear == pytest.approx(192.5)

    # Rolling 15m exit: 09:33:10 -> 09:48:10; 09:38:00 -> capped by hard 09:50; bad timestamp -> 09:50
    d = date(2026, 12, 24)
    assert compute_effective_exit_time("2026-12-24T09:33:10+05:30", d, cfg) == datetime(2026, 12, 24, 9, 48, 10)
    assert compute_effective_exit_time("2026-12-24T09:38:00+05:30", d, cfg) == datetime(2026, 12, 24, 9, 50, 0)
    assert compute_effective_exit_time("invalid", d, cfg) == datetime(2026, 12, 24, 9, 50, 0)

    # Breakeven SL ratchet at +15 -> +1
    pos = Long180Position(
        symbol="NFO:NIFTY_CE", opt_type="CE", strike=24450.0, expiry="2026-12-24",
        lots=10, lot_size=65, tick_size=0.05, target_qty=650, filled_qty=650,
        entry_price=185.0, sl_price=165.0, tp_price=225.0, watch_price=174.0, trigger_price=185.0,
        entry_time="2026-12-24T09:33:10+05:30",
    )
    assert evaluate_open_exit_reason(pos, 190.0, datetime(2026, 12, 24, 9, 46, 0, tzinfo=ZoneInfo("Asia/Kolkata")), cfg) == ""
    assert evaluate_open_exit_reason(pos, 190.0, datetime(2026, 12, 24, 9, 48, 10, tzinfo=ZoneInfo("Asia/Kolkata")), cfg) == "TIME_EXIT"
    assert evaluate_breakeven_sl(pos, 199.9, cfg) is None
    new_sl = evaluate_breakeven_sl(pos, 200.0, cfg)
    assert new_sl is not None
    assert new_sl == pytest.approx(186.0)
    pos.sl_price = float(new_sl)
    assert evaluate_breakeven_sl(pos, 205.0, cfg) is None
    assert evaluate_open_exit_reason(pos, 186.0, datetime(2026, 12, 24, 9, 40, 0), cfg) == "SL_HIT"


def test_u4_min_watch_open_ext_cap_and_stall_exit() -> None:
    today = date(2026, 12, 24)
    insts, quotes = _sample_chain(today)
    cfg = Nifty180BuyerConfig(spot_momentum_minutes=0, opp_decay_max_ratio=0.0)  # isolate U4 watch/ext/stall rules

    # 24450CE=174 & 24500PE=176 pass; when excluded, 24500CE=142 (<155) and 24450PE=148 (<155) are rejected
    ce_x, pe_x, msg_x = select_0925_watch_candidates(
        insts,
        lambda syms: ({k: quotes[k] for k in syms if k in quotes}, {}),
        24480.0,
        today,
        cfg,
        "2026-12-24T09:25:01",
        excluded_symbols={"NIFTY26DEC24450CE", "NIFTY26DEC24500PE"},
    )
    assert ce_x is None and pe_x is None and msg_x == "NO_CANDIDATES"

    # Boundary: 155.0 accepted, 154.99 rejected
    quotes_b = dict(quotes)
    quotes_b["NFO:NIFTY26DEC24450CE"] = {"last_price": 155.0, "oi": 5000, "depth": {"buy": [{"price": 154.5}], "sell": [{"price": 155.0}]}}
    quotes_b["NFO:NIFTY26DEC24500PE"] = {"last_price": 154.95, "oi": 5000, "depth": {"buy": [{"price": 154.5}], "sell": [{"price": 154.95}]}}
    ce_b, pe_b, msg_b = select_0925_watch_candidates(
        insts,
        lambda syms: ({k: quotes_b[k] for k in syms if k in quotes_b}, {}),
        24480.0,
        today,
        cfg,
        "2026-12-24T09:25:01",
    )
    assert msg_b == "OK" and ce_b is not None and ce_b.watch_price == pytest.approx(155.0)
    assert pe_b is None

    # Open extension cap: open=25000, 0.30% = 75 pts. +76 pts (>0.30%) rejected; +74 pts (<=0.30%) accepted
    w_ce = WatchCandidate("CE", "NFO:NIFTY_CE", 25000.0, "2026-12-24", 65, 0.05, 174.0, "09:25")
    w_pe = WatchCandidate("PE", "NFO:NIFTY_PE", 25000.0, "2026-12-24", 65, 0.05, 176.0, "09:25")
    q_trig = {
        "NFO:NIFTY_CE": {"last_price": 188.0, "depth": {"sell": [{"price": 188.0}]}},
        "NFO:NIFTY_PE": {"last_price": 188.0, "depth": {"sell": [{"price": 188.0}]}},
    }
    w_hi, _, r_hi = evaluate_0930_trigger(w_ce, w_pe, lambda _s: (q_trig, {}), cfg, spot_ltp=25076.0, spot_open=25000.0)
    assert w_hi is None and "ext" in r_hi
    w_ok, px_ok, _ = evaluate_0930_trigger(w_ce, w_pe, lambda _s: (q_trig, {}), cfg, spot_ltp=25074.0, spot_open=25000.0)
    assert w_ok is w_ce and px_ok == pytest.approx(188.0)
    # Bearish extension check (-76 pts rejected, -74 pts accepted)
    w_bear_hi, _, r_bhi = evaluate_0930_trigger(w_ce, w_pe, lambda _s: (q_trig, {}), cfg, spot_ltp=24924.0, spot_open=25000.0)
    assert w_bear_hi is None and "ext" in r_bhi
    w_bear_ok, _, _ = evaluate_0930_trigger(w_ce, w_pe, lambda _s: (q_trig, {}), cfg, spot_ltp=24926.0, spot_open=25000.0)
    assert w_bear_ok is w_pe

    # Stall exit: at 7m59s underwater -> holds; at 8m00s underwater (< entry_price) -> STALL_EXIT; >= entry_price -> holds
    pos = Long180Position(
        symbol="NFO:NIFTY_CE", opt_type="CE", strike=25000.0, expiry="2026-12-24",
        lots=10, lot_size=65, tick_size=0.05, target_qty=650, filled_qty=650,
        entry_price=185.0, sl_price=165.0, tp_price=225.0, watch_price=174.0, trigger_price=185.0,
        entry_time="2026-12-24T09:30:05+05:30",
    )
    assert evaluate_open_exit_reason(pos, 180.0, datetime(2026, 12, 24, 9, 38, 4, tzinfo=ZoneInfo("Asia/Kolkata")), cfg) == ""
    assert evaluate_open_exit_reason(pos, 180.0, datetime(2026, 12, 24, 9, 38, 5, tzinfo=ZoneInfo("Asia/Kolkata")), cfg) == "STALL_EXIT"
    assert evaluate_open_exit_reason(pos, 185.0, datetime(2026, 12, 24, 9, 38, 5, tzinfo=ZoneInfo("Asia/Kolkata")), cfg) == ""
    # SL_HIT takes priority over STALL_EXIT
    assert evaluate_open_exit_reason(pos, 165.0, datetime(2026, 12, 24, 9, 38, 5, tzinfo=ZoneInfo("Asia/Kolkata")), cfg) == "SL_HIT"


def test_u4m_spot_momentum_and_opp_decay_filters() -> None:
    ist = ZoneInfo("Asia/Kolkata")
    now = datetime(2026, 12, 24, 9, 30, 10, tzinfo=ist)

    # resolve_spot_reference ignores wrong date, too-old (>4m30s), and future (>now-3m), picks latest in [target-90s, target]
    hist = {
        "2026-12-23T09:27:00+05:30": 24000.0,  # prior day
        "2026-12-24T09:25:00+05:30": 24410.0,  # >90s before 09:27:10 target
        "2026-12-24T09:26:50+05:30": 24470.0,  # within [09:25:40, 09:27:10]
        "2026-12-24T09:27:05+05:30": 24482.0,  # closer to target 09:27:10
        "2026-12-24T09:27:15+05:30": 24499.0,  # after 09:27:10 target (<3m old)
    }
    assert resolve_spot_reference(hist, now, lookback_minutes=3) == pytest.approx(24482.0)
    assert resolve_spot_reference({"2026-12-24T09:25:00+05:30": 24410.0}, now, lookback_minutes=3) is None

    cfg = Nifty180BuyerConfig()  # spot_momentum_minutes=3, opp_decay_max_ratio=0.97
    w_ce = WatchCandidate("CE", "NFO:NIFTY_CE", 24450.0, "2026-12-24", 65, 0.05, 174.0, "09:25")
    w_pe = WatchCandidate("PE", "NFO:NIFTY_PE", 24500.0, "2026-12-24", 65, 0.05, 176.0, "09:25")
    # 176.0 * 0.97 = 170.72
    q_opp_flat = {
        "NFO:NIFTY_CE": {"last_price": 186.0, "depth": {"sell": [{"price": 186.0}]}},
        "NFO:NIFTY_PE": {"last_price": 171.0, "depth": {"sell": [{"price": 171.0}]}},
    }
    q_opp_decayed = {
        "NFO:NIFTY_CE": {"last_price": 186.0, "depth": {"sell": [{"price": 186.0}]}},
        "NFO:NIFTY_PE": {"last_price": 170.5, "depth": {"sell": [{"price": 170.5}]}},
    }

    # Missing spot_ref fails closed
    w0, _, r0 = evaluate_0930_trigger(w_ce, w_pe, lambda _s: (q_opp_decayed, {}), cfg, spot_ltp=24500.0, spot_open=24460.0, spot_ref=0.0)
    assert w0 is None and "momentum ref unavailable" in r0

    # Spot <= spot_ref blocks CE even when above open and PE decayed
    w1, _, r1 = evaluate_0930_trigger(w_ce, w_pe, lambda _s: (q_opp_decayed, {}), cfg, spot_ltp=24495.0, spot_open=24460.0, spot_ref=24495.0)
    assert w1 is None and "3m_ref" in r1

    # PE not decayed (>= 0.97 * 176 = 170.72) blocks CE even when spot > spot_ref
    w2, _, r2 = evaluate_0930_trigger(w_ce, w_pe, lambda _s: (q_opp_flat, {}), cfg, spot_ltp=24505.0, spot_open=24460.0, spot_ref=24495.0)
    assert w2 is None and "opp PE" in r2

    # Missing opposite quote fails closed when opp_cand is present
    q_missing_opp = {"NFO:NIFTY_CE": {"last_price": 186.0, "depth": {"sell": [{"price": 186.0}]}}}
    w_miss, _, r_miss = evaluate_0930_trigger(w_ce, w_pe, lambda _s: (q_missing_opp, {}), cfg, spot_ltp=24505.0, spot_open=24460.0, spot_ref=24495.0)
    assert w_miss is None and "opp PE no quote" in r_miss

    # Both pass -> triggers CE
    w_ok, px_ok, r_ok = evaluate_0930_trigger(w_ce, w_pe, lambda _s: (q_opp_decayed, {}), cfg, spot_ltp=24505.0, spot_open=24460.0, spot_ref=24495.0)
    assert w_ok is w_ce and px_ok == pytest.approx(186.0) and r_ok == "TRIGGER"

    # Symmetric PE check: spot < open, spot < spot_ref, CE <= 174 * 0.97 (168.78)
    q_pe_ok = {
        "NFO:NIFTY_CE": {"last_price": 168.5, "depth": {"sell": [{"price": 168.5}]}},
        "NFO:NIFTY_PE": {"last_price": 187.0, "depth": {"sell": [{"price": 187.0}]}},
    }
    w_pe_ok, px_pe, r_pe = evaluate_0930_trigger(w_ce, w_pe, lambda _s: (q_pe_ok, {}), cfg, spot_ltp=24410.0, spot_open=24460.0, spot_ref=24425.0)
    assert w_pe_ok is w_pe and px_pe == pytest.approx(187.0) and r_pe == "TRIGGER"

    # Only CE watched (watch_pe=None) passes opp check cleanly
    w_single, px_s, _ = evaluate_0930_trigger(w_ce, None, lambda _s: (q_missing_opp, {}), cfg, spot_ltp=24505.0, spot_open=24460.0, spot_ref=24495.0)
    assert w_single is w_ce and px_s == pytest.approx(186.0)
