from __future__ import annotations

import json
from datetime import time

import pytest

from strategy.nifty_180_buyer.models import (
    Long180Position,
    Nifty180BuyerConfig,
    Nifty180BuyerState,
    WatchCandidate,
)
from strategy.nifty_180_buyer.specs import DEFAULT_180_SPECS, DESK_NAME


def test_config_and_state_lossless_roundtrip_and_validation() -> None:
    assert DESK_NAME == "DESK5_NIFTY_180_BUYER"
    assert DEFAULT_180_SPECS.entry_threshold == 180.0
    assert DEFAULT_180_SPECS.max_entry_price == 205.0
    assert DEFAULT_180_SPECS.min_watch_price == 155.0
    assert DEFAULT_180_SPECS.sl_points == 20.0
    assert DEFAULT_180_SPECS.tp_points == 40.0
    assert DEFAULT_180_SPECS.lots == 10
    assert DEFAULT_180_SPECS.default_lot_size == 65
    assert DEFAULT_180_SPECS.strike_step == 50.0
    assert DEFAULT_180_SPECS.watch_hhmm == "09:25"
    assert DEFAULT_180_SPECS.entry_hhmm == "09:30"
    assert DEFAULT_180_SPECS.exit_hhmm == "09:50"
    assert DEFAULT_180_SPECS.entry_grace_seconds == 300
    assert DEFAULT_180_SPECS.hold_minutes == 15
    assert DEFAULT_180_SPECS.spot_token == 256265
    assert DEFAULT_180_SPECS.require_open_dir is True
    assert DEFAULT_180_SPECS.max_open_ext_pct == 0.30
    assert DEFAULT_180_SPECS.spot_momentum_minutes == 3
    assert DEFAULT_180_SPECS.opp_decay_max_ratio == 0.97
    assert DEFAULT_180_SPECS.be_trigger_points == 15.0
    assert DEFAULT_180_SPECS.be_offset_points == 1.0
    assert DEFAULT_180_SPECS.stall_exit_minutes == 8
    assert DEFAULT_180_SPECS.stall_min_gain == 0.0

    cfg = Nifty180BuyerConfig.from_dict(
        {
            "lots": 10,
            "watch_time": "09:25",
            "entry_time": "09:30",
            "exit_time": "09:50",
            "custom_meta": "keep_me",
        }
    )
    assert cfg.lots == 10 and cfg.product == "MIS"
    assert cfg.watch_time == time(9, 25) and cfg.exit_time == time(9, 50)
    assert cfg.entry_grace_seconds == 300
    assert cfg.hold_minutes == 15
    assert cfg.require_open_dir is True
    assert cfg.min_watch_price == 155.0
    assert cfg.max_open_ext_pct == 0.30
    assert cfg.spot_momentum_minutes == 3
    assert cfg.opp_decay_max_ratio == 0.97
    assert cfg.be_trigger_points == 15.0
    assert cfg.be_offset_points == 1.0
    assert cfg.stall_exit_minutes == 8
    assert cfg.stall_min_gain == 0.0
    assert cfg.skip_dte0 is False
    assert cfg.vix_max_level == 0.0
    assert cfg.skip_event_days is False
    assert cfg.ignore_holidays is False
    assert cfg.telegram_enabled is True
    assert Nifty180BuyerConfig.from_dict(cfg.to_dict()).extra["custom_meta"] == "keep_me"

    watch_ce = WatchCandidate(
        side="CE",
        symbol="NFO:NIFTY26DEC24500CE",
        strike=24500.0,
        expiry="2026-12-31",
        lot_size=65,
        tick_size=0.05,
        watch_price=174.5,
        captured_at="2026-12-25T09:25:01",
        extra={"oi": 1000},
    )
    pos = Long180Position(
        symbol="NFO:NIFTY26DEC24500CE",
        opt_type="CE",
        strike=24500.0,
        expiry="2026-12-31",
        lots=10,
        lot_size=65,
        tick_size=0.05,
        target_qty=650,
        filled_qty=650,
        entry_price=182.5,
        sl_price=162.5,
        tp_price=222.5,
        watch_price=174.5,
        trigger_price=182.0,
        extra={"tag": "x"},
    )
    state = Nifty180BuyerState(
        date="2026-12-25",
        mode="PAPER",
        status="OPEN",
        watch_ce=watch_ce,
        open_spot=24450.5,
        spot_history={"2026-12-25T09:27:00+05:30": 24460.0},
        position=pos,
        extra={"v": 99},
    )
    raw_json = json.dumps(state.to_dict())
    restored = Nifty180BuyerState.from_dict(json.loads(raw_json))
    assert restored.watch_ce is not None and restored.watch_ce.extra["oi"] == 1000
    assert restored.open_spot == pytest.approx(24450.5)
    assert restored.spot_history == {"2026-12-25T09:27:00+05:30": 24460.0}
    assert restored.position is not None and restored.position.extra["tag"] == "x"
    assert restored.extra["v"] == 99

    with pytest.raises(ValueError):
        Nifty180BuyerConfig(sl_points=0.0)
    with pytest.raises(ValueError):
        Nifty180BuyerConfig(max_entry_price=175.0, entry_threshold=180.0)
    with pytest.raises(ValueError):
        Nifty180BuyerConfig(watch_time=time(9, 35), entry_time=time(9, 30))


def test_config_json_roundtrip_and_additional_bounds() -> None:
    cfg = Nifty180BuyerConfig(
        mode="live",
        product="nrml",
        order_type="market",
        watch_time=time(9, 25, 15),
        extra={"nested": {"a": 1}},
    )
    assert cfg.mode == "LIVE"
    assert cfg.product == "NRML"
    assert cfg.order_type == "MARKET"

    payload = json.loads(json.dumps(cfg.to_dict()))
    restored = Nifty180BuyerConfig.from_dict(payload)
    assert restored.watch_time == time(9, 25, 15)
    assert restored.entry_time == time(9, 30)
    assert restored.exit_time == time(9, 50)
    assert restored.extra["nested"] == {"a": 1}

    for kwargs in [
        {"lots": 0},
        {"entry_threshold": 0.0},
        {"tp_points": -1.0},
        {"entry_time": time(9, 50), "exit_time": time(9, 50)},
        {"entry_grace_seconds": 4},
        {"hold_minutes": -1},
        {"be_trigger_points": -1.0},
        {"be_trigger_points": 10.0, "be_offset_points": 12.0},
        {"poll_seconds": 0},
        {"vix_min_level": -0.5},
        {"vix_min_level": 18.0, "vix_max_level": 16.0},
        {"vix_max_level": -0.5},
        {"vix_ma_days": -1},
        {"min_watch_price": -1.0},
        {"min_watch_price": 185.0, "entry_threshold": 180.0},
        {"max_open_ext_pct": -0.1},
        {"spot_momentum_minutes": -1},
        {"opp_decay_max_ratio": -0.1},
        {"opp_decay_max_ratio": float("nan")},
        {"stall_exit_minutes": -1},
        {"stall_min_gain": float("nan")},
        {"mode": "SANDBOX"},
        {"product": "CNC"},
        {"order_type": "SL"},
    ]:
        with pytest.raises(ValueError):
            Nifty180BuyerConfig(**kwargs)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        Nifty180BuyerConfig.from_dict({"watch_time": "invalid"})


def test_state_and_position_lossless_and_validation() -> None:
    pos = Long180Position(
        "NFO:NIFTY_CE",
        "CE",
        24450.0,
        "2026-12-24",
        10,
        65,
        0.05,
        650,
        325,
        185.0,
        165.0,
        225.0,
        174.0,
        185.0,
        exit_filled_qty=130,
    )
    assert pos.remaining_qty == 195
    assert pos.product == "MIS"

    state = Nifty180BuyerState.from_dict(
        {
            "date": "2026-12-24",
            "mode": "paper",
            "status": "WATCHING",
            "watch_pe": {
                "side": "pe",
                "symbol": "NFO:NIFTY_PE",
                "strike": 24500.0,
                "expiry": "2026-12-24",
                "lot_size": 65,
                "tick_size": 0.05,
                "watch_price": 176.0,
                "captured_at": "2026-12-24T09:25:00",
                "extra_pe": True,
            },
            "spot_history": {
                "2026-12-24T09:27:00+05:30": "24495.5",
                "": 24000.0,
                "bad": "nan",
                "neg": -5.0,
            },
            "closed_trades": [{"symbol": "NFO:NIFTY_CE", "net_pnl": 1200.0}],
            "realized_pnl": 1200.0,
            "unknown_top": "abc",
        }
    )
    assert state.mode == "PAPER"
    assert state.watch_pe is not None
    assert state.watch_pe.side == "PE"
    assert state.watch_pe.extra["extra_pe"] is True
    assert state.spot_history == {"2026-12-24T09:27:00+05:30": pytest.approx(24495.5)}
    assert state.closed_trades == [{"symbol": "NFO:NIFTY_CE", "net_pnl": 1200.0}]
    assert state.extra["unknown_top"] == "abc"

    with pytest.raises(ValueError):
        WatchCandidate(
            side="XX",
            symbol="NFO:NIFTY_CE",
            strike=24500.0,
            expiry="2026-12-24",
            lot_size=65,
            tick_size=0.05,
            watch_price=170.0,
            captured_at="09:25",
        )
    with pytest.raises(ValueError):
        Nifty180BuyerState(status="INVALID_STATUS")


def test_as_bool_string_parsing_and_to_dict_precedence() -> None:
    cfg_false = Nifty180BuyerConfig.from_dict(
        {
            "skip_dte0": "false",
            "skip_event_days": " 0 ",
            "ignore_holidays": "NO",
            "telegram_enabled": "off",
        }
    )
    assert cfg_false.skip_dte0 is False
    assert cfg_false.skip_event_days is False
    assert cfg_false.ignore_holidays is False
    assert cfg_false.telegram_enabled is False

    cfg_empty = Nifty180BuyerConfig.from_dict({"telegram_enabled": ""})
    assert cfg_empty.telegram_enabled is False

    cfg_true = Nifty180BuyerConfig.from_dict(
        {
            "skip_dte0": "true",
            "skip_event_days": " 1 ",
            "ignore_holidays": "YES",
            "telegram_enabled": "on",
        }
    )
    assert cfg_true.skip_dte0 is True
    assert cfg_true.skip_event_days is True
    assert cfg_true.ignore_holidays is True
    assert cfg_true.telegram_enabled is True

    with pytest.raises(ValueError):
        Nifty180BuyerConfig.from_dict({"skip_dte0": "maybe"})

    # Live typed fields must always take precedence over colliding extra keys in to_dict()
    cfg = Nifty180BuyerConfig(
        mode="PAPER",
        lots=10,
        extra={"mode": "LIVE", "lots": 99, "watch_time": "11:00", "custom": "kept"},
    )
    cfg_d = cfg.to_dict()
    assert cfg_d["mode"] == "PAPER"
    assert cfg_d["lots"] == 10
    assert cfg_d["watch_time"] == "09:25"
    assert cfg_d["custom"] == "kept"

    cand = WatchCandidate(
        side="CE",
        symbol="NFO:NIFTY_CE",
        strike=24450.0,
        expiry="2026-12-24",
        lot_size=65,
        tick_size=0.05,
        watch_price=174.0,
        captured_at="09:25",
        extra={"watch_price": 999.0, "side": "PE", "oi": 100},
    )
    cand_d = cand.to_dict()
    assert cand_d["watch_price"] == 174.0
    assert cand_d["side"] == "CE"
    assert cand_d["oi"] == 100

    pos = Long180Position(
        symbol="NFO:NIFTY_CE",
        opt_type="CE",
        strike=24450.0,
        expiry="2026-12-24",
        lots=10,
        lot_size=65,
        tick_size=0.05,
        target_qty=650,
        filled_qty=650,
        entry_price=185.0,
        sl_price=165.0,
        tp_price=225.0,
        watch_price=174.0,
        trigger_price=185.0,
        extra={"filled_qty": 0, "entry_price": 1.0, "tag": "ok"},
    )
    pos_d = pos.to_dict()
    assert pos_d["filled_qty"] == 650
    assert pos_d["entry_price"] == 185.0
    assert pos_d["tag"] == "ok"

    st = Nifty180BuyerState(
        date="2026-12-24",
        mode="PAPER",
        status="COMPLETED",
        extra={"status": "OPEN", "realized_pnl": -999.0, "note": "keep"},
    )
    st_d = st.to_dict()
    assert st_d["status"] == "COMPLETED"
    assert st_d["realized_pnl"] == 0.0
    assert st_d["note"] == "keep"
