import pytest

from strategy.mcx_spreads.models import McxSpreadConfig, SpreadPositionState
from strategy.mcx_spreads.specs import compute_mcx_spread_leg_charges, get_mcx_spread_spec
from strategy.order_manager import OrderManager
from strategy.protocols import OrderExecutionPort


def test_order_manager_satisfies_order_execution_port_with_buy() -> None:
    om = OrderManager(mode="PAPER", product="NRML")
    assert isinstance(om, OrderExecutionPort)


def test_goldm_spec_and_charges() -> None:
    spec = get_mcx_spread_spec("GOLDM")
    assert spec.contract_multiplier == 10
    assert spec.strike_step == 500.0
    assert spec.tick_size == 0.50

    sell_chg = compute_mcx_spread_leg_charges("SELL", 3000.0, multiplier=10, lots=2)
    buy_chg = compute_mcx_spread_leg_charges("BUY", 1650.0, multiplier=10, lots=2)
    assert sell_chg["turnover"] == 60000.0
    assert sell_chg["ctt"] == 30.0
    assert buy_chg["ctt"] == 0.0
    assert buy_chg["stamp"] > 0.0

    with pytest.raises(ValueError):
        get_mcx_spread_spec("UNKNOWN_COMMODITY")


def test_models_roundtrip_preserves_extra_keys() -> None:
    cfg = McxSpreadConfig.from_dict({"lots": 2, "symbol": "GOLDM", "custom_flag": "abc"})
    assert cfg.lots == 2
    assert cfg.to_dict()["custom_flag"] == "abc"

    state = SpreadPositionState.from_dict({"status": "OPEN", "short_tsym": "MCX:GOLDM26DEC128000PE", "legacy_note": 42})
    assert state.status == "OPEN"
    d = state.to_dict()
    assert d["short_tsym"] == "MCX:GOLDM26DEC128000PE"
    assert d["legacy_note"] == 42
