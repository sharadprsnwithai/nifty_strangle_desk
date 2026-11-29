from datetime import date
import pytest
from strategy.mcx_desk.specs import load_specs, SpecMismatch


def _row(name, lot, tick=0.1, strike=100.0, seg="MCX-OPT", typ="CE", exp=date(2026, 12, 15)):
    return {
        "name": name,
        "lot_size": lot,
        "tick_size": tick,
        "strike": strike,
        "segment": seg,
        "instrument_type": typ,
        "expiry": exp,
        "tradingsymbol": f"{name}X{int(strike)}{typ}",
    }


def test_specs_built_from_dump_and_rupees_per_point():
    rows = [
        _row("CRUDEOILM", 10, strike=6000),
        _row("CRUDEOILM", 10, strike=6050),
        _row("GOLDM", 100, tick=0.5, strike=130000),
        _row("GOLDM", 100, tick=0.5, strike=130100),
    ]
    specs = load_specs(rows, ["CRUDEOILM", "GOLDM"])
    assert specs["CRUDEOILM"].rupees_per_point == 10.0
    assert specs["GOLDM"].rupees_per_point == 10.0  # 100g lot / 10g quote unit
    assert specs["CRUDEOILM"].strike_step == 50.0
    assert specs["CRUDEOILM"].mis_allowed is True
    assert specs["GOLDM"].mis_allowed is False


def test_spec_mismatch_halts_symbol():
    with pytest.raises(SpecMismatch):
        load_specs([_row("CRUDEOILM", 100)], ["CRUDEOILM"])
