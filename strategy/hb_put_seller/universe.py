"""Dynamic Top-50 High-Beta liquid NSE F&O stock universe builder and cache."""
from __future__ import annotations

import logging
import time as time_mod
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from kite.client import is_token_error
from strategy.hb_put_seller.models import HbPutSellerConfig, UniverseSnapshot, UniverseStock
from strategy.hb_put_seller.sectors import backfill_universe_sectors, resolve_stock_sector
from strategy.indicators import NIFTY_INDEX_TOKEN
from strategy.protocols import QuoteFeed
from strategy.state_store import JsonStateStore

logger = logging.getLogger("strategy.hb_put_seller.universe")
_IST = ZoneInfo("Asia/Kolkata")
_INDEX_UNDERLYINGS = frozenset({"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50", "SENSEX", "BANKEX"})


def _parse_daily_series(records: Sequence[Dict[str, Any]]) -> pd.Series:
    """Convert Kite daily historical bars to a date-indexed close Series."""
    if not records:
        return pd.Series(dtype=float)
    df = pd.DataFrame(records)
    if "date" not in df.columns or "close" not in df.columns:
        return pd.Series(dtype=float)
    dts = pd.to_datetime(df["date"])
    if dts.dt.tz is not None:
        dts = dts.dt.tz_convert(_IST).dt.tz_localize(None)
    df["d"] = dts.dt.date
    df = df.drop_duplicates(subset=["d"]).sort_values("d")
    return pd.Series(df["close"].astype(float).values, index=df["d"].values)


def compute_ols_beta(
    stock_closes: pd.Series,
    index_closes: pd.Series,
    lookback_days: int = 60,
    min_obs: int = 40,
) -> Optional[float]:
    """Compute trailing OLS beta of daily stock returns vs NIFTY 50 returns."""
    if stock_closes.empty or index_closes.empty:
        return None
    s_ret = stock_closes.pct_change().dropna()
    i_ret = index_closes.pct_change().dropna()
    aligned = pd.concat([s_ret.rename("s"), i_ret.rename("i")], axis=1).dropna().tail(lookback_days)
    if len(aligned) < min_obs:
        return None
    var_i = float(aligned["i"].var(ddof=1))
    if var_i <= 0.0:
        return None
    cov = float(aligned["s"].cov(aligned["i"]))
    return round(cov / var_i, 4)


def extract_fno_equity_map(
    nse_instruments: Sequence[Dict[str, Any]],
    nfo_instruments: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """Return (nse_token_by_symbol, lot_size_by_symbol) for active NSE F&O equities."""
    nse_tokens: Dict[str, int] = {}
    for inst in nse_instruments:
        if str(inst.get("instrument_type", "")).upper() == "EQ" and str(inst.get("segment", "")).upper() == "NSE":
            sym = str(inst.get("tradingsymbol", "")).strip().upper()
            raw_tok = inst.get("instrument_token")
            if sym and raw_tok:
                nse_tokens[sym] = int(raw_tok)

    lot_by_sym: Dict[str, int] = {}
    for inst in nfo_instruments:
        if str(inst.get("instrument_type", "")).upper() not in ("CE", "PE"):
            continue
        name = str(inst.get("name", "")).strip().upper()
        if not name or name in _INDEX_UNDERLYINGS or name not in nse_tokens:
            continue
        raw_lot = inst.get("lot_size")
        if raw_lot and name not in lot_by_sym:
            lot_by_sym[name] = int(raw_lot)

    eligible_tokens = {sym: nse_tokens[sym] for sym in sorted(lot_by_sym)}
    return eligible_tokens, lot_by_sym


class HighBetaUniverseManager:
    """Builds, caches, and refreshes the Top-N High-Beta liquid NSE F&O universe."""

    def __init__(
        self,
        kite: QuoteFeed,
        config: HbPutSellerConfig,
        state_store: Optional[JsonStateStore] = None,
        sleep_fn: Callable[[float], Any] = time_mod.sleep,
        rate_limit_sec: float = 0.36,
    ) -> None:
        self.kite = kite
        self.config = config
        self.store = state_store or JsonStateStore(config.universe_file)
        self.sleep_fn = sleep_fn
        self.rate_limit_sec = max(0.0, float(rate_limit_sec))

    def load_cached(self) -> Optional[UniverseSnapshot]:
        raw = self.store.load()
        if not raw:
            return None
        snap = UniverseSnapshot.from_dict(raw)
        return snap if snap.stocks else None

    def is_stale(self, snapshot: Optional[UniverseSnapshot], today: date) -> bool:
        if snapshot is None or not snapshot.stocks or not snapshot.updated_at:
            return True
        try:
            updated_d = datetime.fromisoformat(snapshot.updated_at).date()
        except ValueError:
            return True
        return (today - updated_d).days >= self.config.universe_refresh_days

    def get_or_refresh(
        self,
        today: date,
        nse_instruments: Optional[Sequence[Dict[str, Any]]] = None,
        nfo_instruments: Optional[Sequence[Dict[str, Any]]] = None,
        force_refresh: bool = False,
    ) -> UniverseSnapshot:
        cached = self.load_cached()
        if not force_refresh and not self.is_stale(cached, today):
            assert cached is not None
            if backfill_universe_sectors(cached):
                self.store.save(cached.to_dict())
            return cached
        return self.refresh(today, nse_instruments=nse_instruments, nfo_instruments=nfo_instruments, existing=cached)

    def refresh(
        self,
        today: date,
        nse_instruments: Optional[Sequence[Dict[str, Any]]] = None,
        nfo_instruments: Optional[Sequence[Dict[str, Any]]] = None,
        existing: Optional[UniverseSnapshot] = None,
    ) -> UniverseSnapshot:
        nse_list = list(nse_instruments) if nse_instruments is not None else self.kite.instruments("NSE")
        nfo_list = list(nfo_instruments) if nfo_instruments is not None else self.kite.instruments("NFO")
        tokens_by_sym, lots_by_sym = extract_fno_equity_map(nse_list, nfo_list)

        prior = existing or self.load_cached()
        pinned = list(prior.pinned) if prior else []
        excluded_set = set(self.config.excluded_symbols) | (set(prior.excluded) if prior else set())

        start_d = today - timedelta(days=max(130, self.config.beta_lookback_days * 2))
        from_str = start_d.strftime("%Y-%m-%d")
        to_str = today.strftime("%Y-%m-%d")

        idx_rows = self.kite.historical_data(NIFTY_INDEX_TOKEN, from_str, to_str, "day")
        idx_closes = _parse_daily_series(idx_rows)
        if idx_closes.empty:
            raise RuntimeError("Failed to fetch NIFTY 50 daily closes for beta calculation.")

        candidates: List[UniverseStock] = []
        for sym, token in tokens_by_sym.items():
            if sym in excluded_set:
                continue
            if self.rate_limit_sec > 0:
                self.sleep_fn(self.rate_limit_sec)
            try:
                rows = self.kite.historical_data(token, from_str, to_str, "day")
            except Exception as exc:
                if is_token_error(exc):
                    raise
                logger.warning("Skipping %s during universe refresh: %s", sym, exc)
                continue
            if not rows or len(rows) < 45:
                continue

            df = pd.DataFrame(rows)
            avg_turn_cr = float((df["close"].astype(float) * df["volume"].astype(float)).tail(20).mean()) / 1e7
            if avg_turn_cr < self.config.min_turnover_cr:
                continue

            s_closes = _parse_daily_series(rows)
            beta_val = compute_ols_beta(s_closes, idx_closes, lookback_days=self.config.beta_lookback_days)
            if beta_val is None:
                continue
            if sym not in pinned and beta_val < self.config.min_beta:
                continue

            candidates.append(
                UniverseStock(
                    symbol=sym,
                    nse_token=token,
                    beta60=beta_val,
                    avg_turnover_cr=round(avg_turn_cr, 2),
                    last_close=round(float(df["close"].iloc[-1]), 2),
                    lot_size=lots_by_sym.get(sym, 1),
                    sector=resolve_stock_sector(sym),
                )
            )

        by_sym = {c.symbol: c for c in candidates}
        selected: List[UniverseStock] = []
        seen: set[str] = set()
        for sym in pinned:
            if sym in by_sym and sym not in seen:
                selected.append(by_sym[sym])
                seen.add(sym)

        ranked = sorted(candidates, key=lambda c: (c.beta60, c.avg_turnover_cr), reverse=True)
        for item in ranked:
            if len(selected) >= self.config.top_beta_n:
                break
            if item.symbol not in seen:
                selected.append(item)
                seen.add(item.symbol)

        snap = UniverseSnapshot(
            updated_at=datetime.now(_IST).isoformat(),
            lookback_days=self.config.beta_lookback_days,
            min_beta=self.config.min_beta,
            min_turnover_cr=self.config.min_turnover_cr,
            pinned=pinned,
            excluded=sorted(excluded_set),
            stocks=selected,
        )
        self.store.save(snap.to_dict())
        logger.info("Refreshed High-Beta F&O universe: %d stocks saved to %s.", len(selected), self.store.state_file)
        return snap
