from datetime import date, datetime

import pytest

from ml.kronos_intraday.universe_loader import (
    UniverseInstrument,
    filter_nse_universe,
    parse_nse_ban_csv,
    resolve_mcx_universe,
)


def test_parse_nse_ban_csv():
    csv_text = (
        "Securities in Ban For Trade Date 05-DEC-2026:\n"
        "\n"
        "1,SAIL\n"
        "2,IDEA\n"
        "3,M&M\n"
        "4,M&MFIN\n"
        "5,BAJAJ-AUTO\n"
        "6\n"
        "  infy  \n"
    )
    assert parse_nse_ban_csv(csv_text) == {
        "SAIL",
        "IDEA",
        "M&M",
        "M&MFIN",
        "BAJAJ-AUTO",
        "INFY",
    }


def test_parse_nse_ban_csv_ignores_headers_and_punctuation_only():
    csv_text = (
        "Securities in Ban For Trade Date 05-DEC-2026:\n"
        "Sr No,Symbol\n"
        "1,---\n"
        "2,&&&\n"
        "3,L&TFH\n"
    )
    assert parse_nse_ban_csv(csv_text) == {"L&TFH"}


def test_filter_nse_universe_excludes_non_fo_banned_and_earnings():
    nfo = [
        {"name": "TRENT", "instrument_type": "CE", "expiry": date(2026, 12, 29)},
        {"name": "SAIL", "instrument_type": "CE", "expiry": date(2026, 12, 29)},
        {"name": "BSE", "instrument_type": "PE", "expiry": date(2026, 12, 29)},
        {"name": "M&M", "instrument_type": "CE", "expiry": date(2026, 12, 29)},
    ]
    nse = [
        {"tradingsymbol": "NIFTY 50", "instrument_token": 256265},
        {"tradingsymbol": "TRENT", "instrument_token": 101},
        {"tradingsymbol": "SAIL", "instrument_token": 102},
        {"tradingsymbol": "BSE", "instrument_token": 103},
        {"tradingsymbol": "HITACHI", "instrument_token": 104},
        {"tradingsymbol": "M&M", "instrument_token": 105},
    ]
    items = filter_nse_universe(
        momentum_symbols=["TRENT", "SAIL", "BSE", "HITACHI", "m&m"],
        nfo_instruments=nfo,
        nse_instruments=nse,
        ban_symbols={"sail"},
        earnings_blackout={"bse"},
        sector_map={"TRENT": "RETAIL", "BSE": "FINANCIALS", "M&M": "AUTO"},
    )
    eligible = [i.symbol for i in items if not i.excluded_reasons]
    assert eligible == ["NIFTY 50", "TRENT", "M&M"]

    by_sym = {i.symbol: i for i in items}
    assert isinstance(by_sym["TRENT"], UniverseInstrument)
    assert by_sym["TRENT"].execution_enabled is True
    assert by_sym["TRENT"].sector_or_group == "RETAIL"
    assert by_sym["SAIL"].excluded_reasons == ["NSE_FO_BAN"]
    assert by_sym["SAIL"].execution_enabled is False
    assert by_sym["BSE"].excluded_reasons == ["EARNINGS_OR_CORP_ACTION"]
    assert by_sym["HITACHI"].excluded_reasons == ["NOT_IN_FO"]
    assert by_sym["M&M"].sector_or_group == "AUTO"


def test_filter_nse_universe_flags_missing_nse_token():
    nfo = [{"name": "GHOST", "instrument_type": "CE", "expiry": date(2026, 12, 29)}]
    items = filter_nse_universe(
        momentum_symbols=["GHOST"],
        nfo_instruments=nfo,
        nse_instruments=[],
        ban_symbols=set(),
        earnings_blackout=set(),
        sector_map={},
    )
    by_sym = {i.symbol: i for i in items}
    assert by_sym["NIFTY 50"].instrument_token == 256265
    assert by_sym["GHOST"].instrument_token == 0
    assert by_sym["GHOST"].excluded_reasons == ["MISSING_NSE_TOKEN"]
    assert by_sym["GHOST"].execution_enabled is False


def test_resolve_mcx_universe_rolls_option_expiry_at_e_minus_3():
    mcx = [
        {
            "name": "CRUDEOIL",
            "tradingsymbol": "CRUDEOIL26DECFUT",
            "instrument_type": "FUT",
            "instrument_token": 5001,
            "expiry": date(2026, 12, 18),
        },
        {
            "name": "CRUDEOILM",
            "tradingsymbol": "CRUDEOILM26DEC6000CE",
            "instrument_type": "CE",
            "instrument_token": 5010,
            "expiry": date(2026, 12, 16),
        },
        {
            "name": "CRUDEOILM",
            "tradingsymbol": "CRUDEOILM27JAN6000CE",
            "instrument_type": "CE",
            "instrument_token": 5011,
            "expiry": date(2027, 1, 15),
        },
        {
            "name": "COPPER",
            "tradingsymbol": "COPPER26DECFUT",
            "instrument_type": "FUT",
            "instrument_token": 6001,
            "expiry": date(2026, 12, 31),
        },
    ]
    # 2026-12-14 is 2 business days before 2026-12-16 -> must roll to 2027-01-15
    items = resolve_mcx_universe(
        mcx,
        trade_date=date(2026, 12, 14),
        symbols=["CRUDEOILM", "COPPER"],
    )
    by_sym = {i.symbol: i for i in items}
    assert by_sym["CRUDEOILM"].underlying_contract == "MCX:CRUDEOIL26DECFUT"
    assert by_sym["CRUDEOILM"].active_option_expiry == date(2027, 1, 15)
    assert by_sym["CRUDEOILM"].execution_enabled is True
    assert by_sym["COPPER"].execution_enabled is False


def test_resolve_mcx_universe_e_minus_3_boundary_and_date_formats():
    mcx = [
        {
            "name": "GOLD",
            "tradingsymbol": "GOLD27FEBFUT",
            "instrument_type": "FUT",
            "instrument_token": 7001,
            "expiry": "2027-02-05",
        },
        {
            "name": "GOLDM",
            "tradingsymbol": "GOLDM26DEC75000CE",
            "instrument_type": "CE",
            "instrument_token": 7010,
            "expiry": datetime(2026, 12, 18, 0, 0),
        },
        {
            "name": "GOLDM",
            "tradingsymbol": "GOLDM27JAN75000PE",
            "instrument_type": "PE",
            "instrument_token": 7011,
            "expiry": "2027-01-25",
        },
    ]
    # Mon 2026-12-14 -> Fri 2026-12-18 is 4 business days (> 3) => keep Dec 18
    items_4bd = resolve_mcx_universe(mcx, trade_date=date(2026, 12, 14), symbols=["GOLDM"])
    assert items_4bd[0].active_option_expiry == date(2026, 12, 18)

    # Tue 2026-12-15 -> Fri 2026-12-18 is 3 business days (<= 3) => roll to Jan 25
    items_3bd = resolve_mcx_universe(mcx, trade_date=date(2026, 12, 15), symbols=["GOLDM"])
    assert items_3bd[0].active_option_expiry == date(2027, 1, 25)


def test_resolve_mcx_universe_missing_futures_and_unsupported_symbol():
    items = resolve_mcx_universe([], trade_date=date(2026, 12, 14), symbols=["ZINC"])
    assert len(items) == 1
    assert items[0].execution_enabled is False
    assert items[0].excluded_reasons == ["NO_ACTIVE_FUTURES"]

    with pytest.raises(ValueError, match="Unsupported MCX symbol"):
        resolve_mcx_universe([], trade_date=date(2026, 12, 14), symbols=["UNKNOWN"])
