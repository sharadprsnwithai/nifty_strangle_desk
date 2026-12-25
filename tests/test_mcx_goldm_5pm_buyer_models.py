from strategy.mcx_goldm_5pm_buyer.models import Mcx5pmBuyerConfig, Mcx5pmPositionState


def test_config_defaults_and_lossless_roundtrip() -> None:
    cfg = Mcx5pmBuyerConfig()
    assert cfg.mode == "PAPER"
    assert cfg.symbol == "GOLDM"
    assert cfg.product == "NRML"
    assert cfg.lots == 2
    assert cfg.tp_pct == 0.10
    assert cfg.option_sl_pct == 0.0
    assert cfg.max_trades_per_day == 2
    assert cfg.dte_min == 3
    assert cfg.dte_max == 45
    assert cfg.entry_start_ist == "16:30"
    assert cfg.entry_end_ist == "21:30"
    assert cfg.exit_time_ist == "23:00"
    assert cfg.max_spread_pct == 0.04
    assert cfg.poll_interval_sec == 5
    assert cfg.idle_poll_interval_sec == 60
    assert cfg.reconcile_interval_sec == 60
    assert cfg.state_file == "data/mcx_goldm_5pm_buyer_state.json"

    raw = cfg.to_dict()
    raw["future_flag"] = "keep-me"
    raw["lots"] = 3
    raw["idle_poll_interval_sec"] = 45
    restored = Mcx5pmBuyerConfig.from_dict(raw)
    assert restored.lots == 3
    assert restored.idle_poll_interval_sec == 45
    assert restored.to_dict()["future_flag"] == "keep-me"


def test_state_roundtrip_reset_active_leg_and_reset_day() -> None:
    raw = {
        "symbol": "GOLDM",
        "contract_multiplier": 10,
        "mode": "LIVE",
        "status": "OPEN",
        "trade_date": "2026-12-25",
        "trades_today": 1,
        "last_signal_bar_dt": "2026-12-25T16:30:00+05:30",
        "last_exit_bar_dt": "2026-12-25T16:45:00+05:30",
        "last_exit_dt": "2026-12-25T16:40:00+05:30",
        "last_eval_bar_dt": "2026-12-25T16:30:00+05:30",
        "direction": "BULL",
        "opt_type": "CE",
        "opt_tsym": "MCX:GOLDM27JAN130000CE",
        "opt_strike": 130000.0,
        "opt_expiry": "2027-01-25",
        "fut_symbol": "MCX:GOLDM27FEBFUT",
        "entry_time": "2026-12-25T16:30:05+05:30",
        "entry_bar_dt": "2026-12-25T16:30:00+05:30",
        "entry_order_id": "ENT1",
        "tp_order_id": "TP1",
        "filled_qty": 2,
        "entry_price": 2000.0,
        "tp_price": 2200.0,
        "sl_price": 0.0,
        "entry_charges": 115.5,
        "realized_net_pnl_today": 1500.0,
        "closed_trades": [{"opt_tsym": "MCX:GOLDM27JAN129500PE", "net_pnl": 1500.0}],
        "_exit_retries": 2,
        "_unconfirmed_extra_slice": "UNCONFIRMED_ENTRY",
        "custom_extra": {"note": "preserve"},
    }
    state = Mcx5pmPositionState.from_dict(raw)
    assert state.status == "OPEN"
    assert state.tp_order_id == "TP1"
    serialized = state.to_dict()
    assert serialized["custom_extra"] == {"note": "preserve"}
    assert serialized["closed_trades"] is not state.closed_trades

    state.reset_active_leg()
    assert state.status == "IDLE"
    assert state.opt_tsym == ""
    assert state.tp_order_id == ""
    assert state.filled_qty == 0
    assert state.trades_today == 1
    assert state.realized_net_pnl_today == 1500.0
    assert len(state.closed_trades) == 1
    assert state.last_signal_bar_dt == "2026-12-25T16:30:00+05:30"
    assert "_exit_retries" not in state.extra
    assert "_unconfirmed_extra_slice" not in state.extra
    assert state.extra["custom_extra"] == {"note": "preserve"}

    state.reset_day("2026-12-26")
    assert state.trade_date == "2026-12-26"
    assert state.trades_today == 0
    assert state.realized_net_pnl_today == 0.0
    assert state.last_signal_bar_dt == ""
    assert state.last_exit_dt == ""
    assert len(state.closed_trades) == 1
