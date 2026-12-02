"""Scanner for FP-ALL NSE Stock Swing Strategy (15D Base + Institutional Footprints)."""

from __future__ import annotations

import logging
import os
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

from strategy.holidays import is_trading_holiday
from strategy.stock_swing.config import StockSwingConfig

logger = logging.getLogger("stock_swing.scanner")


def _latest_trading_session(today: date) -> date:
    """Most recent NSE trading session on or before `today` (weekends/holidays skipped)."""
    d = today
    for _ in range(10):
        if not is_trading_holiday(d)[0]:
            return d
        d -= timedelta(days=1)
    return today


def compute_indicators(g: pd.DataFrame, nifty_ret60: pd.Series) -> pd.DataFrame:
    """Compute technical + institutional footprint indicators for one stock."""
    g = g.sort_index().copy()
    g["ema20"] = g["close"].ewm(span=20, adjust=False).mean()
    g["ema50"] = g["close"].ewm(span=50, adjust=False).mean()
    g["ema150"] = g["close"].ewm(span=150, adjust=False).mean()
    g["avg_vol20"] = g["volume"].rolling(20).mean()
    g["turnover20"] = (g["close"] * g["volume"]).rolling(20).mean()

    prev_close = g["close"].shift(1)
    tr = pd.concat(
        [
            g["high"] - g["low"],
            (g["high"] - prev_close).abs(),
            (g["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    g["atr14"] = tr.rolling(14).mean()
    g["high_200"] = g["high"].rolling(200, min_periods=120).max()
    g["swing_low_5"] = g["low"].rolling(5).min()
    g["consol_high_15"] = g["high"].rolling(15).max()
    consol_low_15 = g["low"].rolling(15).min()
    g["consol_range_15"] = (g["consol_high_15"] - consol_low_15) / consol_low_15

    # Footprint 1: Pocket Pivot inside 15D base
    is_up = g["close"] > prev_close
    is_down = g["close"] < prev_close
    down_vol = g["volume"].where(is_down, 0.0)
    max_down_vol_10 = down_vol.rolling(10).max().shift(1)
    pocket_pivot_day = is_up & (g["volume"] > max_down_vol_10)
    g["fp_pocket_pivot_15d"] = pocket_pivot_day.rolling(15).max().fillna(0).astype(bool)

    # Footprint 2: 20D Up-Volume / Down-Volume >= 1.25
    up_vol_20 = g["volume"].where(is_up, 0.0).rolling(20).sum()
    down_vol_20 = g["volume"].where(is_down, 0.0).rolling(20).sum()
    g["fp_accum_ratio"] = (up_vol_20 / down_vol_20.replace(0.0, np.nan)).fillna(0.0) >= 1.25

    # Footprint 3: 60D Relative Strength > Nifty 50
    stock_ret60 = g["close"].pct_change(60)
    aligned_nifty_ret60 = nifty_ret60.reindex(g.index).ffill()
    g["fp_rs_leader"] = stock_ret60 > aligned_nifty_ret60

    uptrend = (g["close"] > g["ema50"]) & (g["ema50"] > g["ema150"])
    near_high = g["close"] >= 0.80 * g["high_200"]
    vol_dry = g["volume"].rolling(3).mean() < g["avg_vol20"]
    liquid = (g["close"] > 100.0) & (g["turnover20"] >= 25_00_00_000.0)

    g["setup_fp_all"] = (
        uptrend
        & near_high
        & vol_dry
        & liquid
        & (g["consol_range_15"] <= 0.15)
        & g["fp_pocket_pivot_15d"]
        & g["fp_accum_ratio"]
        & g["fp_rs_leader"]
    )
    return g


class StockSwingScanner:
    """Scans the NSE universe for FP-ALL entries and exit signals on open holdings."""

    def __init__(self, config: StockSwingConfig, symbols: Optional[List[str]] = None, kite_client: Any = None):
        self.config = config
        self.symbols = symbols if symbols is not None else config.default_universe_symbols(config.universe_file)
        self.kite = kite_client

    @staticmethod
    def _normalize_kite_df(records: List[dict]) -> pd.DataFrame:
        df = pd.DataFrame(records)
        if df.empty:
            return df
        dt = pd.to_datetime(df["date"])
        if dt.dt.tz is not None:
            dt = dt.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
        df["date"] = dt.dt.normalize()
        df = df.drop_duplicates(subset=["date"]).sort_values("date").set_index("date")
        return df[["open", "high", "low", "close", "volume"]].dropna()

    def fetch_nifty_data(self, period: str = "1y") -> pd.DataFrame:
        """Fetch Nifty 50 daily OHLCV from Kite API (+ local cache), falling back to yfinance."""
        if self.kite and hasattr(self.kite, "historical_data"):
            try:
                cache_path = Path(getattr(self.config, "nifty_cache_file", "data/nifty_kite_daily.parquet"))
                cached = pd.DataFrame()
                if cache_path.exists():
                    try:
                        cached = pd.read_parquet(cache_path)
                        cached.index = pd.to_datetime(cached.index).tz_localize(None)
                    except Exception:
                        cached = pd.DataFrame()

                end_dt = datetime.now()
                if not cached.empty and len(cached) >= 200:
                    last_d = pd.Timestamp(cached.index.max()).date()
                    start_dt = datetime.combine(last_d - timedelta(days=5), datetime.min.time())
                else:
                    start_dt = end_dt - timedelta(days=400)

                recs = self.kite.historical_data(
                    256265, start_dt.strftime("%Y-%m-%d"), end_dt.strftime("%Y-%m-%d"), "day"
                )
                fresh = self._normalize_kite_df(recs or [])
                merged = pd.concat([cached, fresh]) if not cached.empty else fresh
                merged = merged[~merged.index.duplicated(keep="last")].sort_index()

                # Overlay live NIFTY 50 quote for today's bar when available
                if hasattr(self.kite, "quote"):
                    try:
                        q = (self.kite.quote(["NSE:NIFTY 50"]) or {}).get("NSE:NIFTY 50") or {}
                        ltp = q.get("last_price")
                        if ltp and float(ltp) > 0:
                            ohlc = q.get("ohlc") or {}
                            today_ts = pd.Timestamp(_latest_trading_session(end_dt.date())).normalize()
                            merged.loc[today_ts] = {
                                "open": float(ohlc.get("open") or ltp),
                                "high": float(ohlc.get("high") or ltp),
                                "low": float(ohlc.get("low") or ltp),
                                "close": float(ltp),
                                "volume": float(q.get("volume") or 0.0),
                            }
                            merged = merged.sort_index()
                    except Exception as qe:
                        logger.debug("Nifty live quote overlay skipped: %s", qe)

                if not merged.empty and len(merged) >= 160:
                    try:
                        cache_path.parent.mkdir(parents=True, exist_ok=True)
                        tmp = cache_path.with_suffix(".parquet.tmp")
                        merged.to_parquet(tmp)
                        os.replace(tmp, cache_path)
                    except Exception as ce:
                        logger.debug("Could not persist nifty cache: %s", ce)
                    out = merged.rename(
                        columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}
                    )
                    return out[["Open", "High", "Low", "Close", "Volume"]].dropna()
            except Exception as e:
                logger.warning("Kite Nifty fetch failed (falling back to yfinance): %s", e)

        df = yf.download("^NSEI", period=period, auto_adjust=True, progress=False)
        if df is None or df.empty:
            raise RuntimeError("Failed to fetch Nifty 50 (^NSEI) data from Yahoo Finance.")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.index = pd.to_datetime(df.index).tz_localize(None)
        return df[["Open", "High", "Low", "Close", "Volume"]].dropna()

    def fetch_universe_data(self, symbols: List[str], period: str = "1y") -> Dict[str, pd.DataFrame]:
        """Fetch daily OHLCV via Kite API (+ local cache) first, falling back to yfinance."""
        if not symbols:
            return {}

        if self.kite and hasattr(self.kite, "historical_data") and hasattr(self.kite, "instruments"):
            try:
                cache_path = Path(getattr(self.config, "daily_cache_file", "data/stock_swing_kite_daily.parquet"))
                out: Dict[str, pd.DataFrame] = {}
                if cache_path.exists():
                    try:
                        cdf = pd.read_parquet(cache_path)
                        cdf["date"] = pd.to_datetime(cdf["date"]).dt.tz_localize(None)
                        for sym, grp in cdf.groupby("symbol"):
                            if sym in symbols:
                                g = grp.sort_values("date").drop_duplicates(subset=["date"]).set_index("date")
                                out[sym] = g[["open", "high", "low", "close", "volume"]].dropna()
                    except Exception as e:
                        logger.warning("Failed reading stock cache %s: %s", cache_path, e)
                        out = {}

                today_d = _latest_trading_session(datetime.now().date())
                prev_d = _latest_trading_session(today_d - timedelta(days=1))
                need_full = [s for s in symbols if s not in out or len(out[s]) < 160]
                need_delta = [
                    s for s in symbols
                    if s not in need_full and pd.Timestamp(out[s].index.max()).date() < prev_d
                ]
                to_fetch = need_full + need_delta
                if to_fetch:
                    insts = self.kite.instruments("NSE")
                    if isinstance(insts, list) and insts:
                        tok_map = {
                            i["tradingsymbol"]: int(i["instrument_token"])
                            for i in insts
                            if isinstance(i, dict) and i.get("segment") == "NSE" and i.get("tradingsymbol") in set(to_fetch)
                        }
                        end_dt = datetime.now()
                        for sym in to_fetch:
                            tok = tok_map.get(sym)
                            if not tok:
                                continue
                            if sym in need_full:
                                start_dt = end_dt - timedelta(days=400)
                            else:
                                last_d = pd.Timestamp(out[sym].index.max()).date()
                                start_dt = datetime.combine(last_d - timedelta(days=3), datetime.min.time())
                            try:
                                recs = self.kite.historical_data(
                                    tok, start_dt.strftime("%Y-%m-%d"), end_dt.strftime("%Y-%m-%d"), "day"
                                )
                                fresh = self._normalize_kite_df(recs or [])
                                if not fresh.empty:
                                    merged = pd.concat([out[sym], fresh]) if sym in out else fresh
                                    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
                                    out[sym] = merged
                            except Exception as fe:
                                logger.debug("Kite historical fetch failed for %s: %s", sym, fe)
                            time.sleep(0.35)

                valid_out = {s: g for s, g in out.items() if len(g) >= 160}
                if valid_out:
                    if to_fetch:
                        try:
                            frames = []
                            for s, g in valid_out.items():
                                f = g.tail(450).reset_index()
                                f["symbol"] = s
                                frames.append(f)
                            cache_path.parent.mkdir(parents=True, exist_ok=True)
                            tmp = cache_path.with_suffix(".parquet.tmp")
                            pd.concat(frames, ignore_index=True).to_parquet(tmp)
                            os.replace(tmp, cache_path)
                        except Exception as ce:
                            logger.debug("Could not persist stock cache: %s", ce)
                    return valid_out
            except Exception as e:
                logger.warning("Kite universe fetch failed (falling back to yfinance): %s", e)

        yf_tickers = [f"{s}.NS" for s in symbols]
        raw = yf.download(
            yf_tickers,
            period=period,
            auto_adjust=True,
            group_by="ticker",
            threads=True,
            progress=False,
        )
        out: Dict[str, pd.DataFrame] = {}
        if raw is None or raw.empty:
            return out

        for sym in symbols:
            tk = f"{sym}.NS"
            try:
                if len(symbols) == 1 and not isinstance(raw.columns, pd.MultiIndex):
                    sub = raw.copy()
                else:
                    if tk not in raw.columns.get_level_values(0):
                        continue
                    sub = raw[tk].copy()
                sub = sub.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna()
                sub.index = pd.to_datetime(sub.index).tz_localize(None)
                if len(sub) >= 160:
                    out[sym] = sub
            except Exception as e:
                logger.debug("Skipping %s during batch parse: %s", sym, e)
        return out

    def _overlay_kite_quotes(self, raw_map: Dict[str, pd.DataFrame], bar_date: pd.Timestamp) -> None:
        """Overlay live Kite OHLCV onto today's bar so 15:20 IST scans don't rely on delayed Yahoo candles."""
        if not self.kite or not raw_map or not hasattr(self.kite, "quote"):
            return
        syms = list(raw_map.keys())
        bar_ts = pd.Timestamp(bar_date).normalize()
        for i in range(0, len(syms), 400):
            batch = syms[i : i + 400]
            instruments = [f"NSE:{s}" for s in batch]
            try:
                quotes = self.kite.quote(instruments)
            except Exception as e:
                logger.warning("Kite quote overlay failed (falling back to Yahoo): %s", e)
                return
            if not isinstance(quotes, dict):
                continue
            for sym in batch:
                q = quotes.get(f"NSE:{sym}")
                if not isinstance(q, dict):
                    continue
                ohlc = q.get("ohlc") or {}
                ltp = q.get("last_price")
                vol = q.get("volume")
                if ltp is None or float(ltp) <= 0:
                    continue
                g = raw_map[sym]
                row_vals = {
                    "open": float(ohlc.get("open") or ltp),
                    "high": float(ohlc.get("high") or ltp),
                    "low": float(ohlc.get("low") or ltp),
                    "close": float(ltp),
                    "volume": float(vol if vol is not None else g["volume"].iloc[-1]),
                }
                g.loc[bar_ts] = row_vals
                raw_map[sym] = g.sort_index()

    def scan(
        self,
        open_positions: Dict[str, dict],
        nifty_df: Optional[pd.DataFrame] = None,
        stock_data: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> Dict:
        """Run FP-ALL exit check on open positions and entry scan on universe."""
        data_injected = (nifty_df is not None) or (stock_data is not None)
        ndf = nifty_df if nifty_df is not None else self.fetch_nifty_data()
        ndf = ndf.sort_index()
        nifty_ema50 = ndf["Close"].ewm(span=50, adjust=False).mean()
        nifty_regime_series = (ndf["Close"] > nifty_ema50) & (nifty_ema50 > nifty_ema50.shift(5))
        nifty_ret60 = ndf["Close"].pct_change(60)
        regime_ok = bool(nifty_regime_series.iloc[-2]) if len(nifty_regime_series) >= 2 else False
        latest_nifty_ts = pd.Timestamp(ndf.index[-1])
        latest_nifty_date = latest_nifty_ts.date()

        # Absolute staleness guard. Comparing each stock to the Nifty series is not enough:
        # if BOTH series are a day stale, every symbol "passes" and the desk sizes and stops
        # off yesterday's close. Only enforced for live-fetched data; injected frames (tests,
        # backtests) are the caller's responsibility.
        expected_session = _latest_trading_session(datetime.now().date())
        if not data_injected and latest_nifty_date < expected_session:
            logger.error(
                "Daily data feed is STALE: last Nifty bar is %s but the latest NSE session is %s. "
                "Refusing to scan on stale levels.",
                latest_nifty_date, expected_session,
            )
            return {
                "regime_ok": False,
                "stale": True,
                "nifty_close": round(float(ndf["Close"].iloc[-1]), 2),
                "nifty_ema50": round(float(nifty_ema50.iloc[-1]), 2),
                "exits": [],
                "holds": [],
                "candidates": [],
            }

        target_syms = sorted(set(self.symbols) | set(open_positions.keys()))
        raw_map = stock_data if stock_data is not None else self.fetch_universe_data(target_syms)
        if stock_data is None and self.kite is not None:
            self._overlay_kite_quotes(raw_map, latest_nifty_ts)

        exits: List[dict] = []
        holds: List[dict] = []
        candidates: List[dict] = []

        for sym, raw_g in raw_map.items():
            if len(raw_g) < 160:
                continue
            last_bar_date = pd.Timestamp(raw_g.index[-1]).date()
            if last_bar_date != latest_nifty_date:
                logger.warning("Stale bar for %s (%s != Nifty %s); skipping evaluation.", sym, last_bar_date, latest_nifty_date)
                if sym in open_positions:
                    pos = open_positions[sym]
                    holds.append(
                        {
                            "symbol": sym,
                            "ltp": float(raw_g["close"].iloc[-1]),
                            "sl_price": float(pos["sl_price"]),
                            "ema20": float(raw_g["close"].ewm(span=20, adjust=False).mean().iloc[-1]),
                            "days_held": int(pos.get("days_held", 0)),
                            "stale": True,
                        }
                    )
                continue
            g = compute_indicators(raw_g, nifty_ret60)
            if len(g) < 2:
                continue
            t_row = g.iloc[-1]
            y_row = g.iloc[-2]
            ltp = float(t_row["close"])

            if sym in open_positions:
                pos = open_positions[sym]
                sl_px = float(pos["sl_price"])
                entry_px = float(pos["entry_price"])
                risk_ps = float(pos["risk_per_share"])
                days_held = int(pos.get("days_held", 0)) + 1
                prev_peak = float(pos.get("peak_price") or entry_px)
                peak_px = max(prev_peak, float(t_row["high"]), ltp)
                trail_arm_r = float(getattr(self.config, "trail_arm_r", 2.0))
                trail_armed = (risk_ps > 0 and ((peak_px - entry_px) / risk_ps) >= trail_arm_r)
                time_stop_days = int(getattr(self.config, "time_stop_days", 15))

                reason: Optional[str] = None
                if float(t_row["low"]) <= sl_px or ltp <= sl_px:
                    reason = "STOP_LOSS"
                elif trail_armed and ltp < float(t_row["ema20"]):
                    reason = "EMA20_TRAIL"
                elif days_held >= time_stop_days and risk_ps > 0 and ((ltp - entry_px) / risk_ps) < 0.5:
                    reason = "TIME_STOP"

                if reason:
                    exits.append(
                        {
                            "symbol": sym,
                            "ltp": ltp,
                            "exit_reason": reason,
                            "days_held": days_held,
                            "ema20": round(float(t_row["ema20"]), 2),
                        }
                    )
                else:
                    holds.append(
                        {
                            "symbol": sym,
                            "ltp": ltp,
                            "sl_price": sl_px,
                            "ema20": round(float(t_row["ema20"]), 2),
                            "days_held": days_held,
                            "peak_price": round(peak_px, 2),
                        }
                    )
                continue

            if not regime_ok:
                continue
            if not bool(y_row["setup_fp_all"]):
                continue

            trigger_high = float(y_row["consol_high_15"])
            avg_vol = float(y_row["avg_vol20"])
            if pd.isna(trigger_high) or pd.isna(avg_vol) or avg_vol <= 0:
                continue

            if ltp > trigger_high and ltp > float(t_row["open"]) and float(t_row["volume"]) >= 1.5 * avg_vol:
                atr = float(y_row["atr14"])
                swing_low = float(y_row["swing_low_5"])
                sl_px = round(min(ltp * 0.97, max(min(swing_low, ltp - 2.0 * atr), ltp * 0.92)), 2)
                risk_ps = ltp - sl_px
                if risk_ps <= 0.02 * ltp:
                    continue
                candidates.append(
                    {
                        "symbol": sym,
                        "ltp": round(ltp, 2),
                        "sl_price": sl_px,
                        "risk_per_share": round(risk_ps, 2),
                        "vol_ratio": round(float(t_row["volume"]) / avg_vol, 2),
                        "trigger_high": round(trigger_high, 2),
                    }
                )

        candidates.sort(key=lambda x: x["vol_ratio"], reverse=True)
        return {
            "regime_ok": regime_ok,
            "nifty_close": round(float(ndf["Close"].iloc[-1]), 2),
            "nifty_ema50": round(float(nifty_ema50.iloc[-1]), 2),
            "exits": exits,
            "holds": holds,
            "candidates": candidates,
        }
