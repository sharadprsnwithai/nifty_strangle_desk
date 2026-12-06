"""NSE F&O Momentum 30 and MCX commodity universe resolution."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np

from ml.kronos_intraday.contracts import MCX_CONTRACT_SPECS

NIFTY_INDEX_TOKEN = 256265
DEFAULT_MCX_SYMBOLS: tuple[str, ...] = (
    "CRUDEOILM",
    "NATGASMINI",
    "GOLDM",
    "SILVERM",
    "COPPER",
    "ZINC",
)
_BAN_TICKER_RE = re.compile(r"[A-Za-z0-9&-]+")
_BAN_HEADER_TOKENS = frozenset({"SYMBOL", "SECURITY", "SECURITIES"})


@dataclass(frozen=True)
class UniverseInstrument:
    """Resolved NSE or MCX instrument metadata and execution eligibility."""

    symbol: str
    segment: str
    underlying_contract: str
    instrument_token: int
    sector_or_group: str
    execution_enabled: bool
    active_option_expiry: Optional[date] = None
    excluded_reasons: List[str] = field(default_factory=list)


def _to_date(val: Any) -> Optional[date]:
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    if isinstance(val, str):
        try:
            return date.fromisoformat(val[:10])
        except ValueError:
            return None
    return None


def _is_valid_ban_ticker(token: str) -> bool:
    if not token or token.upper() in _BAN_HEADER_TOKENS:
        return False
    return bool(_BAN_TICKER_RE.fullmatch(token)) and any(ch.isalpha() for ch in token)


def parse_nse_ban_csv(csv_text: str) -> Set[str]:
    """Parses NSE fo_secban.csv body into uppercase banned symbols."""
    banned: Set[str] = set()
    for raw_line in csv_text.splitlines():
        line = raw_line.strip()
        if not line or line.lower().startswith("securities in ban"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if (
            len(parts) >= 2
            and parts[0].lower() in {"sr no", "sr. no.", "sno", "sl no"}
            and parts[1].upper() in _BAN_HEADER_TOKENS
        ):
            continue
        sym = parts[1] if len(parts) >= 2 and parts[0].isdigit() else parts[0]
        if _is_valid_ban_ticker(sym):
            banned.add(sym.upper())
    return banned


def filter_nse_universe(
    momentum_symbols: Sequence[str],
    nfo_instruments: Sequence[Dict[str, Any]],
    nse_instruments: Sequence[Dict[str, Any]],
    ban_symbols: Set[str],
    earnings_blackout: Set[str],
    sector_map: Dict[str, str],
) -> List[UniverseInstrument]:
    """Builds the NSE index + filtered Momentum 30 F&O universe."""
    fo_names = {
        str(i.get("name", "")).strip().upper()
        for i in nfo_instruments
        if str(i.get("instrument_type", "")).strip().upper() in ("CE", "PE")
    }
    nse_token_by_sym = {
        str(i.get("tradingsymbol", "")).strip().upper(): int(i["instrument_token"])
        for i in nse_instruments
        if i.get("instrument_token") is not None
    }
    ban_upper = {s.strip().upper() for s in ban_symbols}
    earn_upper = {s.strip().upper() for s in earnings_blackout}
    sector_upper = {k.strip().upper(): v for k, v in sector_map.items()}

    universe: List[UniverseInstrument] = [
        UniverseInstrument(
            symbol="NIFTY 50",
            segment="NSE",
            underlying_contract="NSE:NIFTY 50",
            instrument_token=nse_token_by_sym.get("NIFTY 50", NIFTY_INDEX_TOKEN),
            sector_or_group="INDEX",
            execution_enabled=True,
        )
    ]

    for raw_sym in momentum_symbols:
        sym = raw_sym.strip().upper()
        reasons: List[str] = []
        if sym not in fo_names:
            reasons.append("NOT_IN_FO")
        if sym in ban_upper:
            reasons.append("NSE_FO_BAN")
        if sym in earn_upper:
            reasons.append("EARNINGS_OR_CORP_ACTION")
        token = nse_token_by_sym.get(sym, 0)
        if token == 0:
            reasons.append("MISSING_NSE_TOKEN")
        universe.append(
            UniverseInstrument(
                symbol=sym,
                segment="NSE",
                underlying_contract=f"NSE:{sym}",
                instrument_token=token,
                sector_or_group=sector_upper.get(sym, "UNKNOWN"),
                execution_enabled=len(reasons) == 0,
                excluded_reasons=reasons,
            )
        )
    return universe


def _resolve_mcx_symbol(
    sym: str,
    mcx_instruments: Sequence[Dict[str, Any]],
    trade_date: date,
) -> UniverseInstrument:
    if sym not in MCX_CONTRACT_SPECS:
        raise ValueError(f"Unsupported MCX symbol (missing multiplier spec): {sym}")
    spec = MCX_CONTRACT_SPECS[sym]

    futs: List[tuple[date, Dict[str, Any]]] = []
    for item in mcx_instruments:
        if str(item.get("name", "")).strip().upper() != spec.underlying_futures:
            continue
        if str(item.get("instrument_type", "")).strip().upper() != "FUT":
            continue
        exp = _to_date(item.get("expiry"))
        if exp is not None and exp >= trade_date:
            futs.append((exp, item))

    futs.sort(key=lambda pair: pair[0])
    if not futs:
        return UniverseInstrument(
            symbol=sym,
            segment="MCX",
            underlying_contract="",
            instrument_token=0,
            sector_or_group=spec.asset_group,
            execution_enabled=False,
            excluded_reasons=["NO_ACTIVE_FUTURES"],
        )

    _, active_fut = futs[0]
    opt_expiries_set: Set[date] = set()
    for item in mcx_instruments:
        if str(item.get("name", "")).strip().upper() != sym:
            continue
        if str(item.get("instrument_type", "")).strip().upper() not in ("CE", "PE"):
            continue
        exp = _to_date(item.get("expiry"))
        if exp is not None and exp >= trade_date:
            opt_expiries_set.add(exp)

    opt_expiries = sorted(opt_expiries_set)
    # Roll off option contracts with <= 3 trading days to expiry to avoid E-2..E-0 devolvement margins
    trade_iso = trade_date.isoformat()
    eligible_expiries = [
        exp for exp in opt_expiries if int(np.busday_count(trade_iso, exp.isoformat())) > 3
    ]
    chosen_opt_exp = eligible_expiries[0] if eligible_expiries else None

    return UniverseInstrument(
        symbol=sym,
        segment="MCX",
        underlying_contract=f"MCX:{active_fut['tradingsymbol']}",
        instrument_token=int(active_fut["instrument_token"]),
        sector_or_group=spec.asset_group,
        execution_enabled=bool(spec.execution_enabled and chosen_opt_exp is not None),
        active_option_expiry=chosen_opt_exp,
    )


def resolve_mcx_universe(
    mcx_instruments: Sequence[Dict[str, Any]],
    trade_date: date,
    symbols: Sequence[str] = DEFAULT_MCX_SYMBOLS,
) -> List[UniverseInstrument]:
    """Resolves active near-month MCX futures and E-3 rolled option expiries."""
    return [
        _resolve_mcx_symbol(raw_sym.strip().upper(), mcx_instruments, trade_date)
        for raw_sym in symbols
    ]
