"""Tests for High-Beta Liquid F&O Stock Screener."""

from __future__ import annotations

import io
import json
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
from kiteconnect.exceptions import DataException, TokenException

from stock_orb_buyer_desk.models import StockOrbConfig, StockUniverseEntry, UniverseSnapshot
from stock_orb_buyer_desk.ports import UniverseRepository
from stock_orb_buyer_desk.screener import (
    HighBetaScreener,
    YahooDailyFeed,
    compute_ols_beta,
)

_IST = ZoneInfo("Asia/Kolkata")


def _make_nfo_chain(
    underlying: str,
    spot: float,
    expiry: date = date(2026, 12, 31),
    steps_below: int = 25,
    steps_above: int = 25,
    step: float = 10.0,
    lot_size: int = 500,
) -> List[Dict[str, Any]]:
    atm = round(spot / step) * step
    strikes = [atm + i * step for i in range(-steps_below, steps_above + 1)]
    rows: List[Dict[str, Any]] = []
    for strike in strikes:
        for opt_type in ("CE", "PE"):
            rows.append(
                {
                    "name": underlying,
                    "instrument_type": opt_type,
                    "expiry": expiry,
                    "strike": strike,
                    "tradingsymbol": f"{underlying}26DEC{int(strike)}{opt_type}",
                    "lot_size": lot_size,
                    "tick_size": 0.05,
                }
            )
    return rows


def _build_bars_from_returns(
    dates: List[date],
    returns: np.ndarray,
    start_price: float,
    daily_turnover_rs: float,
) -> List[Dict[str, Any]]:
    closes = [start_price]
    for r in returns:
        closes.append(closes[-1] * (1.0 + float(r)))
    bars: List[Dict[str, Any]] = []
    for dt, close_px in zip(dates, closes):
        vol = max(1, int(round(daily_turnover_rs / close_px)))
        bars.append(
            {
                "date": datetime(dt.year, dt.month, dt.day, 9, 15, tzinfo=_IST),
                "open": close_px * 0.995,
                "high": close_px * 1.01,
                "low": close_px * 0.99,
                "close": round(close_px, 4),
                "volume": vol,
            }
        )
    return bars


class _FakeKite:
    def __init__(
        self,
        bars_by_token: Dict[int, Any],
        nfo_instruments: List[Dict[str, Any]],
        nse_instruments: List[Dict[str, Any]],
    ) -> None:
        self.bars_by_token = bars_by_token
        self.nfo_instruments = nfo_instruments
        self.nse_instruments = nse_instruments
        self.historical_calls: List[int] = []
        self.instrument_calls: List[str] = []

    def instruments(self, exchange: str | None = None) -> List[Dict[str, Any]]:
        self.instrument_calls.append(str(exchange))
        if exchange == "NFO":
            return self.nfo_instruments
        if exchange == "NSE":
            return self.nse_instruments
        return []

    def historical_data(
        self,
        instrument_token: int,
        from_date: Any,
        to_date: Any,
        interval: str,
    ) -> List[Dict[str, Any]]:
        self.historical_calls.append(int(instrument_token))
        val = self.bars_by_token[int(instrument_token)]
        if isinstance(val, Exception):
            raise val
        return val


def _trading_dates(n_days: int = 75, end: date = date(2026, 12, 7)) -> List[date]:
    idx = pd.bdate_range(end=end, periods=n_days)
    return [ts.date() for ts in idx]


def test_compute_ols_beta_exact_slope_and_guards() -> None:
    dates = _trading_dates(70)
    rng = np.random.default_rng(7)
    bench_rets = rng.normal(0.0005, 0.01, size=len(dates) - 1)
    bench_prices = [24000.0]
    for r in bench_rets:
        bench_prices.append(bench_prices[-1] * (1.0 + float(r)))

    # Early 10 returns have beta=0.5, trailing 60 returns have beta=1.75
    stock_prices = [500.0]
    for i, r in enumerate(bench_rets):
        mult = 0.5 if i < 9 else 1.75
        stock_prices.append(stock_prices[-1] * (1.0 + mult * float(r)))

    stock_s = pd.Series(stock_prices, index=dates)
    bench_s = pd.Series(bench_prices, index=pd.to_datetime(dates))
    beta = compute_ols_beta(stock_s, bench_s, lookback_days=60, min_overlap=40)
    assert beta == pytest.approx(1.75, rel=1e-6)

    # Insufficient overlap returns None
    assert compute_ols_beta(stock_s.iloc[-30:], bench_s, lookback_days=60, min_overlap=40) is None

    # Zero-variance benchmark returns None
    flat_bench = pd.Series([24000.0] * len(dates), index=dates)
    assert compute_ols_beta(stock_s, flat_bench, lookback_days=60, min_overlap=40) is None


def test_screener_excludes_indices_filters_gates_and_ranks_top_n(tmp_path: Path) -> None:
    dates = _trading_dates(70)
    rng = np.random.default_rng(42)
    bench_rets = rng.normal(0.0004, 0.01, size=len(dates) - 1)

    bars = {
        256265: _build_bars_from_returns(dates, bench_rets, 24000.0, 5000 * 1e7),
        101: _build_bars_from_returns(dates, 1.80 * bench_rets, 800.0, 300.0 * 1e7),
        102: _build_bars_from_returns(dates, 1.40 * bench_rets, 950.0, 250.0 * 1e7),
        103: _build_bars_from_returns(dates, 1.10 * bench_rets, 820.0, 400.0 * 1e7),
        104: _build_bars_from_returns(dates, 2.20 * bench_rets, 400.0, 50.0 * 1e7),  # < 100 Cr
        105: _build_bars_from_returns(dates, 2.00 * bench_rets, 600.0, 200.0 * 1e7),  # lacks 4-ITM CE
        106: _build_bars_from_returns(dates, 1.90 * bench_rets, 500.0, 200.0 * 1e7),  # FUT only
    }
    shortchain_close = bars[105][-1]["close"]

    nfo = (
        _make_nfo_chain("NIFTY", 24000.0, step=50.0)
        + _make_nfo_chain("BANKNIFTY", 52000.0, step=100.0)
        + _make_nfo_chain("TATAMOTORS", 800.0, step=10.0, lot_size=550)
        + _make_nfo_chain("JSWSTEEL", 950.0, step=10.0, lot_size=675)
        + _make_nfo_chain("SBIN", 820.0, step=10.0, lot_size=750)
        + _make_nfo_chain("LOWTURN", 400.0, step=10.0, lot_size=1000)
        + _make_nfo_chain("SHORTCHAIN", shortchain_close, steps_below=2, steps_above=6, step=10.0, lot_size=400)
        + [{"name": "FUTONLY", "instrument_type": "FUT", "expiry": date(2026, 12, 31), "strike": 0.0}]
    )
    nse = [
        {"tradingsymbol": "NIFTY 50", "instrument_type": "EQ", "segment": "INDICES", "instrument_token": 256265},
        {"tradingsymbol": "NIFTY", "instrument_type": "INDEX", "segment": "INDICES", "instrument_token": 256265},
        {"tradingsymbol": "TATAMOTORS", "instrument_type": "EQ", "segment": "NSE", "instrument_token": 101},
        {"tradingsymbol": "JSWSTEEL", "instrument_type": "EQ", "segment": "NSE", "instrument_token": 102},
        {"tradingsymbol": "SBIN", "instrument_type": "EQ", "segment": "NSE", "instrument_token": 103},
        {"tradingsymbol": "LOWTURN", "instrument_type": "EQ", "segment": "NSE", "instrument_token": 104},
        {"tradingsymbol": "SHORTCHAIN", "instrument_type": "EQ", "segment": "NSE", "instrument_token": 105},
        {"tradingsymbol": "FUTONLY", "instrument_type": "EQ", "segment": "NSE", "instrument_token": 106},
        {"tradingsymbol": "BSEONLY", "instrument_type": "EQ", "segment": "BSE", "instrument_token": 107},
    ]
    kite = _FakeKite(bars, nfo, nse)
    cfg = StockOrbConfig(top_n=2, min_turnover_cr=100.0, beta_lookback_days=60)
    uni_file = tmp_path / "high_beta_fno_stocks.json"
    screener = HighBetaScreener(config=cfg, universe_file=uni_file, request_delay_sec=0.0)
    assert isinstance(screener, UniverseRepository)

    snap = screener.refresh(kite, now_dt=datetime(2026, 12, 8, 9, 0, tzinfo=_IST))
    symbols = [s.symbol for s in snap.stocks]
    assert symbols == ["TATAMOTORS", "JSWSTEEL"]
    assert 106 not in kite.historical_calls  # FUTONLY never queried
    assert snap.stocks[0].nse_token == 101
    assert snap.stocks[0].lot_size == 550
    assert snap.stocks[0].beta == pytest.approx(1.80, rel=1e-2)
    assert snap.stocks[0].avg_turnover_cr >= 290.0
    assert uni_file.exists()


def test_screener_tie_breaks_equal_beta_by_turnover(tmp_path: Path) -> None:
    dates = _trading_dates(70)
    rng = np.random.default_rng(11)
    bench_rets = rng.normal(0.0002, 0.01, size=len(dates) - 1)

    nfo = _make_nfo_chain("ALPHA", 500.0) + _make_nfo_chain("OMEGA", 500.0)
    nse = [
        {"tradingsymbol": "ALPHA", "instrument_type": "EQ", "segment": "NSE", "instrument_token": 201},
        {"tradingsymbol": "OMEGA", "instrument_type": "EQ", "segment": "NSE", "instrument_token": 202},
    ]
    bars = {
        256265: _build_bars_from_returns(dates, bench_rets, 24000.0, 5000 * 1e7),
        201: _build_bars_from_returns(dates, 1.50 * bench_rets, 500.0, 150.0 * 1e7),
        202: _build_bars_from_returns(dates, 1.50 * bench_rets, 500.0, 600.0 * 1e7),
    }
    kite = _FakeKite(bars, nfo, nse)
    screener = HighBetaScreener(
        config=StockOrbConfig(top_n=2),
        universe_file=tmp_path / "uni.json",
        request_delay_sec=0.0,
    )
    snap = screener.refresh(kite, now_dt=datetime(2026, 12, 8, 9, 0, tzinfo=_IST))
    assert [s.symbol for s in snap.stocks] == ["OMEGA", "ALPHA"]


def test_screener_preserves_pinned_and_excluded_overrides(tmp_path: Path) -> None:
    dates = _trading_dates(70)
    rng = np.random.default_rng(99)
    bench_rets = rng.normal(0.0003, 0.01, size=len(dates) - 1)

    nfo = (
        _make_nfo_chain("TATAMOTORS", 800.0)
        + _make_nfo_chain("JSWSTEEL", 950.0)
        + _make_nfo_chain("SBIN", 820.0)
    )
    nse = [
        {"tradingsymbol": "TATAMOTORS", "instrument_type": "EQ", "segment": "NSE", "instrument_token": 101},
        {"tradingsymbol": "JSWSTEEL", "instrument_type": "EQ", "segment": "NSE", "instrument_token": 102},
        {"tradingsymbol": "SBIN", "instrument_type": "EQ", "segment": "NSE", "instrument_token": 103},
    ]
    bars = {
        256265: _build_bars_from_returns(dates, bench_rets, 24000.0, 5000 * 1e7),
        101: _build_bars_from_returns(dates, 1.90 * bench_rets, 800.0, 300.0 * 1e7),
        102: _build_bars_from_returns(dates, 1.50 * bench_rets, 950.0, 300.0 * 1e7),
        103: _build_bars_from_returns(dates, 0.80 * bench_rets, 820.0, 300.0 * 1e7),
    }

    uni_file = tmp_path / "high_beta_fno_stocks.json"
    seed = UniverseSnapshot(
        updated_at="2026-11-01T09:00:00+05:30",
        pinned=["SBIN"],
        excluded=["TATAMOTORS"],
        stocks=[StockUniverseEntry(symbol="OLD", nse_token=999, beta=1.0)],
    )
    uni_file.write_text(json.dumps(seed.to_dict()), encoding="utf-8")

    kite = _FakeKite(bars, nfo, nse)
    screener = HighBetaScreener(
        config=StockOrbConfig(top_n=2),
        universe_file=uni_file,
        request_delay_sec=0.0,
    )
    snap = screener.load_or_refresh(kite, now_dt=datetime(2026, 12, 8, 9, 0, tzinfo=_IST))

    assert [s.symbol for s in snap.stocks] == ["SBIN", "JSWSTEEL"]
    assert snap.pinned == ["SBIN"]
    assert snap.excluded == ["TATAMOTORS"]
    assert 101 not in kite.historical_calls  # excluded skipped

    persisted = json.loads(uni_file.read_text(encoding="utf-8"))
    assert persisted["pinned"] == ["SBIN"]
    assert persisted["excluded"] == ["TATAMOTORS"]


def test_screener_staleness_and_cache_reuse(tmp_path: Path) -> None:
    dates = _trading_dates(70)
    rng = np.random.default_rng(5)
    bench_rets = rng.normal(0.0002, 0.01, size=len(dates) - 1)

    nfo = _make_nfo_chain("RELIANCE", 1300.0)
    nse = [{"tradingsymbol": "RELIANCE", "instrument_type": "EQ", "segment": "NSE", "instrument_token": 301}]
    bars = {
        256265: _build_bars_from_returns(dates, bench_rets, 24000.0, 5000 * 1e7),
        301: _build_bars_from_returns(dates, 1.35 * bench_rets, 1300.0, 500.0 * 1e7),
    }

    uni_file = tmp_path / "high_beta_fno_stocks.json"
    fresh_snap = UniverseSnapshot(
        updated_at="2026-12-03T09:00:00+05:30",
        stocks=[StockUniverseEntry(symbol="CACHED", nse_token=999, beta=2.1, avg_turnover_cr=900.0)],
    )
    uni_file.write_text(json.dumps(fresh_snap.to_dict()), encoding="utf-8")

    kite = _FakeKite(bars, nfo, nse)
    screener = HighBetaScreener(
        config=StockOrbConfig(top_n=5, universe_max_age_days=7),
        universe_file=uni_file,
        request_delay_sec=0.0,
    )

    # 5 days old <= 7 -> uses disk cache without calling Kite
    cached = screener.load_or_refresh(kite, now_dt=datetime(2026, 12, 8, 9, 0, tzinfo=_IST))
    assert [s.symbol for s in cached.stocks] == ["CACHED"]
    assert kite.historical_calls == []
    assert kite.instrument_calls == []

    # 8 days old > 7 -> triggers refresh
    stale_now = datetime(2026, 12, 11, 10, 0, tzinfo=_IST)
    refreshed = screener.load_or_refresh(kite, now_dt=stale_now)
    assert [s.symbol for s in refreshed.stocks] == ["RELIANCE"]
    assert len(kite.historical_calls) == 2

    # force_refresh=True refreshes even immediately after
    kite.historical_calls.clear()
    forced = screener.load_or_refresh(kite, force_refresh=True, now_dt=stale_now + timedelta(minutes=1))
    assert [s.symbol for s in forced.stocks] == ["RELIANCE"]
    assert len(kite.historical_calls) == 2


def test_screener_propagates_token_error_and_isolates_stock_errors(tmp_path: Path) -> None:
    dates = _trading_dates(70)
    rng = np.random.default_rng(13)
    bench_rets = rng.normal(0.0002, 0.01, size=len(dates) - 1)

    nfo = _make_nfo_chain("BADSTOCK", 500.0) + _make_nfo_chain("GOODSTOCK", 700.0)
    nse = [
        {"tradingsymbol": "BADSTOCK", "instrument_type": "EQ", "segment": "NSE", "instrument_token": 401},
        {"tradingsymbol": "GOODSTOCK", "instrument_type": "EQ", "segment": "NSE", "instrument_token": 402},
    ]

    # Non-token error on BADSTOCK should not abort GOODSTOCK
    bars_non_token: Dict[int, Any] = {
        256265: _build_bars_from_returns(dates, bench_rets, 24000.0, 5000 * 1e7),
        401: ValueError("corrupt historical payload"),
        402: _build_bars_from_returns(dates, 1.45 * bench_rets, 700.0, 250.0 * 1e7),
    }
    kite_ok = _FakeKite(bars_non_token, nfo, nse)
    screener = HighBetaScreener(
        config=StockOrbConfig(top_n=5),
        universe_file=tmp_path / "uni.json",
        request_delay_sec=0.0,
    )
    snap = screener.refresh(kite_ok, now_dt=datetime(2026, 12, 8, 9, 0, tzinfo=_IST))
    assert [s.symbol for s in snap.stocks] == ["GOODSTOCK"]

    # TokenException must propagate immediately
    bars_token: Dict[int, Any] = {
        256265: _build_bars_from_returns(dates, bench_rets, 24000.0, 5000 * 1e7),
        401: TokenException("Invalid session"),
        402: _build_bars_from_returns(dates, 1.45 * bench_rets, 700.0, 250.0 * 1e7),
    }
    kite_tok = _FakeKite(bars_token, nfo, nse)
    with pytest.raises(TokenException):
        screener.refresh(kite_tok, now_dt=datetime(2026, 12, 8, 9, 0, tzinfo=_IST))


def test_yahoo_daily_feed_and_offline_screener_refresh(tmp_path: Path) -> None:
    dates = _trading_dates(70)
    rng = np.random.default_rng(21)
    bench_rets = rng.normal(0.0003, 0.01, size=len(dates) - 1)

    bench_bars = _build_bars_from_returns(dates, bench_rets, 24000.0, 5000 * 1e7)
    stock_bars = _build_bars_from_returns(dates, 1.60 * bench_rets, 800.0, 320.0 * 1e7)

    def _to_yahoo_json(bars: List[Dict[str, Any]]) -> bytes:
        payload = {
            "chart": {
                "result": [
                    {
                        "timestamp": [int(b["date"].timestamp()) for b in bars],
                        "indicators": {
                            "quote": [
                                {
                                    "open": [b["open"] for b in bars],
                                    "high": [b["high"] for b in bars],
                                    "low": [b["low"] for b in bars],
                                    "close": [b["close"] for b in bars],
                                    "volume": [b["volume"] for b in bars],
                                }
                            ]
                        },
                    }
                ]
            }
        }
        return json.dumps(payload).encode("utf-8")

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            self.close()

    requested_urls: List[str] = []

    def _fake_urlopen(req: Any, timeout: int = 10) -> _FakeResp:
        url = req.full_url if hasattr(req, "full_url") else str(req)
        requested_urls.append(url)
        if "%5ENSEI" in url or "^NSEI" in url:
            return _FakeResp(_to_yahoo_json(bench_bars))
        return _FakeResp(_to_yahoo_json(stock_bars))

    feed = YahooDailyFeed()
    with patch("stock_orb_buyer_desk.screener.urllib.request.urlopen", side_effect=_fake_urlopen):
        nfo = _make_nfo_chain("TATAMOTORS", 800.0, lot_size=550)
        nse = [{"tradingsymbol": "TATAMOTORS", "instrument_type": "EQ", "segment": "NSE", "instrument_token": 101}]
        screener = HighBetaScreener(
            config=StockOrbConfig(top_n=5),
            universe_file=tmp_path / "offline_uni.json",
            yahoo_feed=feed,
            request_delay_sec=0.0,
        )
        snap = screener.refresh(
            kite=None,
            nfo_instruments=nfo,
            nse_instruments=nse,
            now_dt=datetime(2026, 12, 8, 9, 0, tzinfo=_IST),
        )

    assert [s.symbol for s in snap.stocks] == ["TATAMOTORS"]
    assert snap.stocks[0].beta == pytest.approx(1.60, rel=1e-2)
    assert any("TATAMOTORS.NS" in u for u in requested_urls)
    assert any("NSEI" in u for u in requested_urls)


def test_screener_empty_cache_corrupt_cache_kite_data_error_and_pacing(tmp_path: Path) -> None:
    dates = _trading_dates(70)
    rng = np.random.default_rng(31)
    bench_rets = rng.normal(0.0002, 0.01, size=len(dates) - 1)

    nfo = _make_nfo_chain("INFY", 1800.0) + _make_nfo_chain("TCS", 4000.0)
    nse: List[Dict[str, Any]] = [
        {"tradingsymbol": "INFY", "instrument_type": "EQ", "segment": None, "exchange": None, "instrument_token": 501},
        {"tradingsymbol": "TCS", "instrument_type": "EQ", "segment": None, "exchange": "BSE", "instrument_token": 502},
        {"tradingsymbol": "WIPRO", "instrument_type": "EQ", "segment": "NSE", "instrument_token": 503},
    ]
    nfo = nfo + _make_nfo_chain("WIPRO", 550.0)

    bars: Dict[int, Any] = {
        256265: _build_bars_from_returns(dates, bench_rets, 24000.0, 5000 * 1e7),
        501: _build_bars_from_returns(dates, 1.30 * bench_rets, 1800.0, 300.0 * 1e7),
        502: _build_bars_from_returns(dates, 1.90 * bench_rets, 4000.0, 400.0 * 1e7),  # BSE exchange -> excluded
        503: DataException("Too sparse"),  # Non-token KiteException -> skipped cleanly
    }
    kite = _FakeKite(bars, nfo, nse)
    uni_file = tmp_path / "uni.json"

    # Empty stocks list in fresh timestamp still triggers refresh
    uni_file.write_text(
        json.dumps({"updated_at": "2026-12-08T08:00:00+05:30", "stocks": []}),
        encoding="utf-8",
    )
    screener = HighBetaScreener(
        config=StockOrbConfig(top_n=5),
        universe_file=uni_file,
        request_delay_sec=0.05,
    )
    with patch("stock_orb_buyer_desk.screener.time.sleep") as mock_sleep:
        snap = screener.load_or_refresh(kite, now_dt=datetime(2026, 12, 8, 9, 0, tzinfo=_IST))

    assert [s.symbol for s in snap.stocks] == ["INFY"]
    assert 502 not in kite.historical_calls
    assert mock_sleep.call_count == 2  # INFY + WIPRO

    # Corrupt JSON triggers refresh instead of crashing
    uni_file.write_text("{not valid json", encoding="utf-8")
    screener_fast = HighBetaScreener(
        config=StockOrbConfig(top_n=5),
        universe_file=uni_file,
        request_delay_sec=0.0,
    )
    snap2 = screener_fast.load_or_refresh(kite, now_dt=datetime(2026, 12, 8, 9, 5, tzinfo=_IST))
    assert [s.symbol for s in snap2.stocks] == ["INFY"]

    # Missing benchmark bars raises RuntimeError without overwriting cache
    bars_no_bench = dict(bars)
    bars_no_bench[256265] = []
    kite_bad_bench = _FakeKite(bars_no_bench, nfo, nse)
    with pytest.raises(RuntimeError, match="benchmark"):
        screener_fast.refresh(kite_bad_bench, now_dt=datetime(2026, 12, 8, 9, 10, tzinfo=_IST))
    assert json.loads(uni_file.read_text(encoding="utf-8"))["stocks"][0]["symbol"] == "INFY"


def test_screener_handles_schema_invalid_cache_json_gracefully(tmp_path: Path) -> None:
    dates = _trading_dates(70)
    rng = np.random.default_rng(37)
    bench_rets = rng.normal(0.0002, 0.01, size=len(dates) - 1)

    nfo = _make_nfo_chain("INFY", 1800.0)
    nse: List[Dict[str, Any]] = [
        {"tradingsymbol": "INFY", "instrument_type": "EQ", "segment": "NSE", "instrument_token": 501},
    ]
    bars: Dict[int, Any] = {
        256265: _build_bars_from_returns(dates, bench_rets, 24000.0, 5000 * 1e7),
        501: _build_bars_from_returns(dates, 1.30 * bench_rets, 1800.0, 300.0 * 1e7),
    }
    kite = _FakeKite(bars, nfo, nse)
    uni_file = tmp_path / "schema_invalid.json"

    # Valid JSON, invalid field value ("top_n": "bad", "beta": "N/A")
    uni_file.write_text(
        json.dumps(
            {
                "updated_at": "2026-12-08T08:00:00+05:30",
                "top_n": "bad",
                "stocks": [{"symbol": "INFY", "beta": "N/A"}],
            }
        ),
        encoding="utf-8",
    )
    screener = HighBetaScreener(
        config=StockOrbConfig(top_n=5),
        universe_file=uni_file,
        request_delay_sec=0.0,
    )

    # Both load_or_refresh and force refresh recover cleanly instead of raising ValueError/TypeError
    snap = screener.load_or_refresh(kite, now_dt=datetime(2026, 12, 8, 9, 0, tzinfo=_IST))
    assert [s.symbol for s in snap.stocks] == ["INFY"]

    # Also verify force_refresh=True recovers when cache has schema-invalid dict values
    uni_file.write_text(
        json.dumps({"updated_at": 12345, "stocks": [{"symbol": "INFY", "nse_token": "not-an-int"}]}),
        encoding="utf-8",
    )
    snap_forced = screener.load_or_refresh(kite, force_refresh=True, now_dt=datetime(2026, 12, 8, 9, 5, tzinfo=_IST))
    assert [s.symbol for s in snap_forced.stocks] == ["INFY"]
    assert snap_forced.pinned == []
    assert snap_forced.excluded == []


