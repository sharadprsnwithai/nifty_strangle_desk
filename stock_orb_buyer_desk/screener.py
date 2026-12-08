"""High-beta liquid F&O stock screener with Kite and Yahoo Finance daily feeds."""

from __future__ import annotations

import json
import logging
import math
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

from kite.client import is_token_error
from stock_orb_buyer_desk.contracts import has_itm_depth, resolve_stock_monthly_expiry
from stock_orb_buyer_desk.models import StockOrbConfig, StockUniverseEntry, UniverseSnapshot
from strategy.specs import UNDERLYING_SPECS
from strategy.state_store import JsonStateStore

logger = logging.getLogger("stock_orb_buyer_desk.screener")

_IST = ZoneInfo("Asia/Kolkata")
_YAHOO_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
_NIFTY_SPEC = UNDERLYING_SPECS["NIFTY"]
_NIFTY_INDEX_TOKEN: int = _NIFTY_SPEC.index_token or 256265
_NIFTY_BENCHMARK_NAME: str = _NIFTY_SPEC.spot_symbol
_NIFTY_YAHOO_SYMBOL = "^NSEI"

DEFAULT_UNIVERSE_FILE = Path("data") / "high_beta_fno_stocks.json"
_TURNOVER_LOOKBACK_DAYS = 20
_CRORE_IN_RUPEES = 1e7
_BETA_MIN_OVERLAP = 40
_HISTORICAL_CALENDAR_DAYS = 120
_OPTION_TYPES = frozenset({"CE", "PE"})


class DailyBarFeed(Protocol):
    """Protocol for fetching daily OHLCV bar dictionaries for a symbol."""

    def fetch_daily_bars(self, symbol: str, days: int) -> List[Dict[str, Any]]:
        """Fetch recent daily OHLCV bars for ``symbol`` covering roughly ``days`` calendar days."""
        ...


def _resolve_now_ist(now_dt: Optional[datetime]) -> datetime:
    if now_dt is None:
        return datetime.now(_IST)
    if now_dt.tzinfo is None:
        return now_dt.replace(tzinfo=_IST)
    return now_dt.astimezone(_IST)


def _to_bar_date(value: Any) -> Optional[date]:
    if isinstance(value, datetime):
        return value.astimezone(_IST).date() if value.tzinfo is not None else value.date()
    if isinstance(value, date):
        return value
    if value is None:
        return None
    try:
        parsed = pd.to_datetime(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(parsed):
        return None
    if isinstance(parsed, pd.Timestamp):
        if parsed.tzinfo is not None:
            return parsed.tz_convert(_IST).date()
        return parsed.date()
    return None


def _normalize_close_series(series: Optional[pd.Series]) -> pd.Series:
    """Normalize close prices to numeric values indexed monotonically for return alignment."""
    if series is None or series.empty:
        return pd.Series(dtype=float)

    clean = pd.to_numeric(series, errors="coerce").dropna()
    clean = clean[clean > 0]
    if clean.empty:
        return pd.Series(dtype=float)

    if not (isinstance(clean.index, pd.RangeIndex) or pd.api.types.is_integer_dtype(clean.index)):
        normalized_dates = [_to_bar_date(idx) for idx in clean.index]
        valid_mask = [d is not None for d in normalized_dates]
        if any(valid_mask):
            clean = clean.loc[valid_mask].copy()
            clean.index = pd.Index([d for d in normalized_dates if d is not None])

    clean = clean[~clean.index.duplicated(keep="last")]
    return clean.sort_index()


def compute_ols_beta(
    stock_closes: pd.Series,
    benchmark_closes: pd.Series,
    lookback_days: int = 60,
    min_overlap: int = _BETA_MIN_OVERLAP,
) -> Optional[float]:
    """Compute OLS beta ``Cov(R_stock, R_bench) / Var(R_bench)`` on date-aligned returns."""
    stock_clean = _normalize_close_series(stock_closes)
    bench_clean = _normalize_close_series(benchmark_closes)
    if stock_clean.empty or bench_clean.empty:
        return None

    stock_ret = stock_clean.pct_change().dropna()
    bench_ret = bench_clean.pct_change().dropna()
    aligned = pd.concat(
        [stock_ret.rename("stock"), bench_ret.rename("bench")],
        axis=1,
        join="inner",
    ).dropna()

    if lookback_days > 0:
        aligned = aligned.tail(lookback_days)
    if len(aligned) < min_overlap:
        return None

    bench_var = float(aligned["bench"].var(ddof=1))
    if not math.isfinite(bench_var) or bench_var <= 0.0:
        return None

    cov = float(aligned["stock"].cov(aligned["bench"]))
    if not math.isfinite(cov):
        return None

    beta = cov / bench_var
    return float(beta) if math.isfinite(beta) else None


def _resolve_yahoo_symbol(symbol: str) -> str:
    cleaned = symbol.strip()
    upper = cleaned.upper()
    if upper in {_NIFTY_BENCHMARK_NAME, "NIFTY 50", "NIFTY", _NIFTY_YAHOO_SYMBOL}:
        return _NIFTY_YAHOO_SYMBOL
    base = cleaned.split(":")[-1].strip()
    if base.startswith("^") or base.upper().endswith((".NS", ".BO")):
        return base
    return f"{base}.NS"


def _yahoo_range_for_days(days: int) -> str:
    if days <= 30:
        return "1mo"
    if days <= 90:
        return "3mo"
    if days <= 180:
        return "6mo"
    if days <= 365:
        return "1y"
    return "2y"


class YahooDailyFeed:
    """Offline/fallback daily OHLCV bar adapter backed by Yahoo Finance chart API."""

    def __init__(self, timeout: int = 10) -> None:
        self._timeout = timeout

    def fetch_daily_bars(self, symbol: str, days: int = _HISTORICAL_CALENDAR_DAYS) -> List[Dict[str, Any]]:
        """Fetch chronological daily OHLCV bars from Yahoo Finance for ``symbol``."""
        yahoo_sym = urllib.parse.quote(_resolve_yahoo_symbol(symbol), safe="^.")
        range_str = _yahoo_range_for_days(days)
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{yahoo_sym}?interval=1d&range={range_str}"
        req = urllib.request.Request(url, headers=_YAHOO_HEADERS)
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))

        result = payload.get("chart", {}).get("result")
        if not result:
            return []
        node = result[0]
        timestamps = node.get("timestamp") or []
        quote_list = node.get("indicators", {}).get("quote") or [{}]
        quote = quote_list[0] if quote_list else {}
        opens = quote.get("open") or []
        highs = quote.get("high") or []
        lows = quote.get("low") or []
        closes = quote.get("close") or []
        volumes = quote.get("volume") or []

        bars: List[Dict[str, Any]] = []
        for idx, ts in enumerate(timestamps):
            raw_close = closes[idx] if idx < len(closes) else None
            if raw_close is None:
                continue
            close_px = float(raw_close)
            raw_open = opens[idx] if idx < len(opens) else None
            raw_high = highs[idx] if idx < len(highs) else None
            raw_low = lows[idx] if idx < len(lows) else None
            raw_vol = volumes[idx] if idx < len(volumes) else None
            bars.append(
                {
                    "date": datetime.fromtimestamp(int(ts), tz=_IST),
                    "open": float(raw_open) if raw_open is not None else close_px,
                    "high": float(raw_high) if raw_high is not None else close_px,
                    "low": float(raw_low) if raw_low is not None else close_px,
                    "close": close_px,
                    "volume": int(raw_vol) if raw_vol is not None else 0,
                }
            )
        return bars


def _bars_to_daily_df(bars: Any) -> pd.DataFrame:
    """Convert raw Kite/Yahoo daily bar records into a sorted DataFrame."""
    if bars is None:
        return pd.DataFrame(columns=["bar_date", "close", "volume"])
    if isinstance(bars, pd.DataFrame):
        df = bars.copy()
    elif isinstance(bars, Sequence) and not isinstance(bars, (str, bytes)):
        if not bars:
            return pd.DataFrame(columns=["bar_date", "close", "volume"])
        df = pd.DataFrame(bars)
    else:
        return pd.DataFrame(columns=["bar_date", "close", "volume"])

    if df.empty or "close" not in df.columns:
        return pd.DataFrame(columns=["bar_date", "close", "volume"])

    date_col = "date" if "date" in df.columns else ("timestamps" if "timestamps" in df.columns else None)
    if date_col is not None:
        df["bar_date"] = df[date_col].map(_to_bar_date)
    elif isinstance(df.index, pd.DatetimeIndex):
        df["bar_date"] = [_to_bar_date(ts) for ts in df.index]
    else:
        return pd.DataFrame(columns=["bar_date", "close", "volume"])

    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0) if "volume" in df.columns else 0.0
    df = df.dropna(subset=["bar_date", "close"])
    df = df[df["close"] > 0]
    if df.empty:
        return pd.DataFrame(columns=["bar_date", "close", "volume"])

    df = df.sort_values("bar_date").drop_duplicates(subset=["bar_date"], keep="last")
    return df[["bar_date", "close", "volume"]].reset_index(drop=True)


def _group_nfo_options_by_symbol(
    nfo_instruments: Sequence[Mapping[str, Any]],
) -> Dict[str, List[Mapping[str, Any]]]:
    grouped: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for inst in nfo_instruments:
        opt_type = str(inst.get("instrument_type", "")).strip().upper()
        if opt_type not in _OPTION_TYPES:
            continue
        name = str(inst.get("name") or "").strip().upper()
        if name:
            grouped[name].append(inst)
    return grouped


def _extract_nse_equity_tokens(
    nse_instruments: Sequence[Mapping[str, Any]],
) -> Dict[str, Optional[int]]:
    tokens: Dict[str, Optional[int]] = {}
    for inst in nse_instruments:
        if str(inst.get("instrument_type", "")).strip().upper() != "EQ":
            continue
        segment = inst.get("segment")
        if segment not in (None, "") and str(segment).strip().upper() != "NSE":
            continue
        exchange = inst.get("exchange")
        if exchange not in (None, "") and str(exchange).strip().upper() != "NSE":
            continue
        symbol = str(inst.get("tradingsymbol") or "").strip().upper()
        if not symbol:
            continue
        raw_token = inst.get("instrument_token")
        tokens[symbol] = int(raw_token) if raw_token is not None else None
    return tokens


def _extract_lot_size(
    stock_options: Sequence[Mapping[str, Any]],
    symbol: str,
    today_date: date,
    skip_0_1_dte: bool,
) -> int:
    target_expiry: Optional[date] = None
    try:
        target_expiry = resolve_stock_monthly_expiry(
            stock_options,
            symbol,
            today_date,
            skip_0_1_dte=skip_0_1_dte,
        )
    except ValueError:
        target_expiry = None

    fallback_lot = 0
    for inst in stock_options:
        raw_lot = inst.get("lot_size")
        if raw_lot in (None, 0, ""):
            continue
        lot_val = int(raw_lot)
        if lot_val <= 0:
            continue
        if fallback_lot == 0:
            fallback_lot = lot_val
        if target_expiry is not None and _to_bar_date(inst.get("expiry")) == target_expiry:
            return lot_val
    return fallback_lot


def _dedupe_symbols(symbols: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for raw in symbols:
        sym = str(raw).strip().upper()
        if sym and sym not in seen:
            seen.add(sym)
            out.append(sym)
    return out


class HighBetaScreener:
    """Screens NSE F&O stocks for cash liquidity, 4-ITM depth, and trailing OLS beta."""

    def __init__(
        self,
        config: Optional[StockOrbConfig] = None,
        universe_file: Path | str = DEFAULT_UNIVERSE_FILE,
        yahoo_feed: Optional[DailyBarFeed] = None,
        request_delay_sec: float = 0.35,
        offline: bool = False,
        benchmark_token: int = _NIFTY_INDEX_TOKEN,
    ) -> None:
        self.config = config or StockOrbConfig()
        self.universe_file = Path(universe_file)
        self._store = JsonStateStore(self.universe_file)
        self._yahoo_feed: DailyBarFeed = yahoo_feed or YahooDailyFeed()
        self.request_delay_sec = max(0.0, float(request_delay_sec))
        self.offline = offline
        self.benchmark_token = benchmark_token

    def _load_persisted_snapshot(self) -> Optional[UniverseSnapshot]:
        raw = self._store.load()
        if not isinstance(raw, dict):
            return None
        try:
            return UniverseSnapshot.from_dict(raw)
        except (TypeError, ValueError, KeyError) as exc:
            logger.warning("Ignoring schema-invalid universe snapshot at %s: %s", self.universe_file, exc)
            return None

    def _load_existing_overrides(self) -> Tuple[List[str], List[str]]:
        snap = self._load_persisted_snapshot()
        if snap is None:
            return [], []
        return _dedupe_symbols(snap.pinned), _dedupe_symbols(snap.excluded)

    def _is_snapshot_fresh(self, snap: UniverseSnapshot, ref_now: datetime) -> bool:
        if not snap.stocks or not snap.updated_at:
            return False
        try:
            updated_dt = datetime.fromisoformat(snap.updated_at)
        except ValueError:
            return False
        if updated_dt.tzinfo is None:
            updated_dt = updated_dt.replace(tzinfo=_IST)
        else:
            updated_dt = updated_dt.astimezone(_IST)
        age = ref_now - updated_dt
        return age <= timedelta(days=max(0, self.config.universe_max_age_days))

    def load_or_refresh(
        self,
        kite: Any,
        nfo_instruments: Optional[List[Dict[str, Any]]] = None,
        nse_instruments: Optional[List[Dict[str, Any]]] = None,
        force_refresh: bool = False,
        now_dt: Optional[datetime] = None,
    ) -> UniverseSnapshot:
        """Return cached universe if present, non-empty, and fresh; otherwise refresh and persist."""
        ref_now = _resolve_now_ist(now_dt)
        if not force_refresh:
            snap = self._load_persisted_snapshot()
            if snap is not None and self._is_snapshot_fresh(snap, ref_now):
                return snap
        return self.refresh(
            kite,
            nfo_instruments=nfo_instruments,
            nse_instruments=nse_instruments,
            now_dt=ref_now,
        )

    def _fetch_daily_df_boundary(
        self,
        kite: Any,
        symbol: str,
        token: Optional[int],
        from_dt: datetime,
        to_dt: datetime,
        days: int,
    ) -> Optional[pd.DataFrame]:
        """Fetch daily bars at the external SDK/network boundary, propagating token errors."""
        use_kite = kite is not None and not self.offline
        try:
            if use_kite:
                if token is None:
                    raise ValueError(f"Missing NSE instrument token for {symbol}.")
                raw_bars = kite.historical_data(token, from_dt, to_dt, "day")
            else:
                raw_bars = self._yahoo_feed.fetch_daily_bars(symbol, days)
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning("Skipping %s during universe refresh: %s", symbol, exc)
            return None

        try:
            return _bars_to_daily_df(raw_bars)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            logger.warning("Failed to parse daily bars for %s: %s", symbol, exc)
            return None

    def _resolve_instruments(
        self,
        kite: Any,
        nfo_instruments: Optional[List[Dict[str, Any]]],
        nse_instruments: Optional[List[Dict[str, Any]]],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        if nfo_instruments is None:
            if kite is None:
                raise ValueError("nfo_instruments or kite client is required to refresh F&O universe.")
            nfo_instruments = kite.instruments("NFO")
        if nse_instruments is None:
            if kite is None:
                raise ValueError("nse_instruments or kite client is required to refresh F&O universe.")
            nse_instruments = kite.instruments("NSE")
        return nfo_instruments, nse_instruments

    def _evaluate_candidate(
        self,
        symbol: str,
        nse_token: Optional[int],
        stock_options: Sequence[Mapping[str, Any]],
        df: Optional[pd.DataFrame],
        bench_closes: pd.Series,
        ref_date: date,
        is_pinned: bool,
    ) -> Optional[Tuple[StockUniverseEntry, bool]]:
        lot_size = _extract_lot_size(stock_options, symbol, ref_date, self.config.skip_0_1_dte)
        if df is None or df.empty:
            if not is_pinned:
                return None
            return (
                StockUniverseEntry(
                    symbol=symbol,
                    nse_token=nse_token,
                    beta=0.0,
                    avg_turnover_cr=0.0,
                    last_close=0.0,
                    lot_size=lot_size,
                ),
                False,
            )

        last_close = float(df["close"].iloc[-1])
        tail_df = df.tail(_TURNOVER_LOOKBACK_DAYS)
        avg_turnover_rs = float((tail_df["close"] * tail_df["volume"]).mean())
        avg_turnover_cr = round(avg_turnover_rs / _CRORE_IN_RUPEES, 2)

        stock_closes = pd.Series(df["close"].values, index=df["bar_date"])
        beta = compute_ols_beta(
            stock_closes,
            bench_closes,
            lookback_days=self.config.beta_lookback_days,
            min_overlap=_BETA_MIN_OVERLAP,
        )

        liquidity_ok = (
            len(df) >= _TURNOVER_LOOKBACK_DAYS
            and avg_turnover_rs >= self.config.min_turnover_cr * _CRORE_IN_RUPEES
        )
        depth_ok = has_itm_depth(
            stock_options,
            symbol,
            last_close,
            today_date=ref_date,
            skip_0_1_dte=self.config.skip_0_1_dte,
        )
        passed = liquidity_ok and depth_ok and beta is not None

        if not passed and not is_pinned:
            return None

        entry = StockUniverseEntry(
            symbol=symbol,
            nse_token=nse_token,
            beta=round(float(beta), 4) if beta is not None else 0.0,
            avg_turnover_cr=avg_turnover_cr,
            last_close=round(last_close, 2),
            lot_size=lot_size,
        )
        return entry, passed

    def refresh(
        self,
        kite: Any,
        nfo_instruments: Optional[List[Dict[str, Any]]] = None,
        nse_instruments: Optional[List[Dict[str, Any]]] = None,
        now_dt: Optional[datetime] = None,
    ) -> UniverseSnapshot:
        """Rebuild the Top-N high-beta liquid F&O stock universe and persist atomically."""
        ref_now = _resolve_now_ist(now_dt)
        ref_date = ref_now.date()
        pinned, excluded = self._load_existing_overrides()
        pinned_set = set(pinned)
        excluded_set = set(excluded)

        nfo_list, nse_list = self._resolve_instruments(kite, nfo_instruments, nse_instruments)
        nfo_by_symbol = _group_nfo_options_by_symbol(nfo_list)
        nse_tokens = _extract_nse_equity_tokens(nse_list)

        eligible_symbols = sorted((set(nfo_by_symbol.keys()) & set(nse_tokens.keys())) - excluded_set)

        cal_days = max(_HISTORICAL_CALENDAR_DAYS, self.config.beta_lookback_days * 2)
        from_dt = ref_now - timedelta(days=cal_days)
        bench_df = self._fetch_daily_df_boundary(
            kite=kite,
            symbol=_NIFTY_BENCHMARK_NAME,
            token=self.benchmark_token,
            from_dt=from_dt,
            to_dt=ref_now,
            days=cal_days,
        )
        if bench_df is None or bench_df.empty:
            raise RuntimeError(f"Failed to fetch daily benchmark bars for {_NIFTY_BENCHMARK_NAME}.")
        bench_closes = pd.Series(bench_df["close"].values, index=bench_df["bar_date"])

        pinned_entries: Dict[str, StockUniverseEntry] = {}
        passing_candidates: List[StockUniverseEntry] = []

        for symbol in eligible_symbols:
            if self.request_delay_sec > 0:
                time.sleep(self.request_delay_sec)
            df = self._fetch_daily_df_boundary(
                kite=kite,
                symbol=symbol,
                token=nse_tokens[symbol],
                from_dt=from_dt,
                to_dt=ref_now,
                days=cal_days,
            )
            evaluated = self._evaluate_candidate(
                symbol=symbol,
                nse_token=nse_tokens[symbol],
                stock_options=nfo_by_symbol[symbol],
                df=df,
                bench_closes=bench_closes,
                ref_date=ref_date,
                is_pinned=symbol in pinned_set,
            )
            if evaluated is None:
                continue
            entry, passed = evaluated
            if symbol in pinned_set:
                pinned_entries[symbol] = entry
            elif passed:
                passing_candidates.append(entry)

        passing_candidates.sort(key=lambda e: (e.beta, e.avg_turnover_cr), reverse=True)

        selected: List[StockUniverseEntry] = []
        seen: set[str] = set()
        for sym in pinned:
            if sym in pinned_entries and sym not in seen:
                selected.append(pinned_entries[sym])
                seen.add(sym)
        for entry in passing_candidates:
            if len(selected) >= self.config.top_n:
                break
            if entry.symbol not in seen:
                selected.append(entry)
                seen.add(entry.symbol)

        snapshot = UniverseSnapshot(
            updated_at=ref_now.isoformat(),
            benchmark=_NIFTY_BENCHMARK_NAME,
            lookback_days=self.config.beta_lookback_days,
            min_turnover_cr=self.config.min_turnover_cr,
            top_n=self.config.top_n,
            pinned=pinned,
            excluded=excluded,
            stocks=selected[: self.config.top_n],
        )
        self._store.save(snapshot.to_dict())
        return snapshot
