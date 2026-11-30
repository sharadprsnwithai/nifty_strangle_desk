"""Multi-timeframe Technical Gateway (5m/15m/1h on matching future, 1D on back-adjusted continuous)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from strategy.mcx_desk.models import GatewayVerdict

IST = ZoneInfo("Asia/Kolkata")


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def atr_from_bars(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Public ATR in price points.

    Callers must use this (or similar) rather than ADX: ADX is a 0-100 index, and using it
    as a points distance made MCX stops/strike offsets effectively zero or arbitrary.
    """
    if df is None or df.empty:
        return pd.Series(dtype=float)
    return _atr(df, period)


def _adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    atr = _atr(df, period).replace(0.0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)).fillna(0.0)
    return dx.ewm(alpha=1.0 / period, adjust=False).mean()


def _supertrend_direction(df: pd.DataFrame, period: int = 10, mult: float = 3.0) -> int:
    atr = _atr(df, period)
    hl2 = 0.5 * (df["high"] + df["low"])
    upper = hl2 + mult * atr
    lower = hl2 - mult * atr
    close = df["close"].to_numpy()
    u = upper.to_numpy()
    l = lower.to_numpy()
    direction = 1
    for i in range(1, len(close)):
        if close[i] > u[i - 1]:
            direction = 1
        elif close[i] < l[i - 1]:
            direction = -1
    return direction


def _completed_only(df: pd.DataFrame, now_ist: datetime) -> pd.DataFrame:
    if df.empty or "bar_end" not in df.columns:
        return df
    return df[df["bar_end"] <= now_ist].copy()


@dataclass(frozen=True)
class TechnicalSnapshot:
    symbol: str
    underlying_future: str
    ltp: float
    bars_5m: pd.DataFrame
    bars_15m: pd.DataFrame
    bars_1h: pd.DataFrame
    bars_1d_adjusted: pd.DataFrame
    atm_iv: float
    pcr: float
    call_wall: Optional[float]
    put_wall: Optional[float]
    liquid_window_start_ist: time = time(17, 0)


class TechnicalGateway:
    def __init__(
        self,
        adx_min_neutral: float = 18.0,
        adx_intraday: float = 20.0,
        adx_positional: float = 22.0,
        vwap_warmup_minutes: int = 30,
    ) -> None:
        self.adx_min_neutral = adx_min_neutral
        self.adx_intraday = adx_intraday
        self.adx_positional = adx_positional
        self.vwap_warmup_minutes = vwap_warmup_minutes

    def _neutral(self, reason: str, now_ist: datetime, inputs_hash: str) -> GatewayVerdict:
        return GatewayVerdict(
            gateway_name="technical",
            direction="NEUTRAL",
            horizon="NONE",
            confidence=0.0,
            conviction=None,
            veto=False,
            veto_reason=None,
            rationale=reason,
            generated_at=now_ist,
            expires_at=now_ist + timedelta(minutes=15),
            inputs_hash=inputs_hash,
        )

    def evaluate(self, snap: TechnicalSnapshot, now_ist: datetime) -> GatewayVerdict:
        b5 = _completed_only(snap.bars_5m, now_ist)
        b15 = _completed_only(snap.bars_15m, now_ist)
        b1h = _completed_only(snap.bars_1h, now_ist)
        b1d = _completed_only(snap.bars_1d_adjusted, now_ist)

        ihash = hashlib.sha256(
            json.dumps({"sym": snap.symbol, "ltp": snap.ltp, "n5": len(b5), "n15": len(b15)}, sort_keys=True).encode()
        ).hexdigest()[:12]

        anchor_dt = datetime.combine(now_ist.date(), snap.liquid_window_start_ist, tzinfo=IST)
        if anchor_dt <= now_ist < anchor_dt + timedelta(minutes=self.vwap_warmup_minutes):
            return self._neutral("VWAP_WARMUP_WINDOW", now_ist, ihash)

        if len(b5) < 25 or len(b15) < 20 or len(b1h) < 20 or len(b1d) < 55:
            return self._neutral("INSUFFICIENT_BARS", now_ist, ihash)

        adx_15m = float(_adx(b15, 14).iloc[-1])
        if adx_15m < self.adx_min_neutral:
            return self._neutral(f"LOW_15M_ADX:{adx_15m:.1f}", now_ist, ihash)

        # Intraday 5m VWAP (anchored at liquid_window_start_ist) & EMA(9/21)
        vwap_bars = b5[b5["date"] >= anchor_dt] if "date" in b5.columns else b5
        if vwap_bars.empty:
            vwap_bars = b5.tail(12)
        tp = (vwap_bars["high"] + vwap_bars["low"] + vwap_bars["close"]) / 3.0
        vol = vwap_bars["volume"].replace(0, 1)
        vwap = float((tp * vol).sum() / vol.sum())

        c5 = float(b5["close"].iloc[-1])
        ema9 = float(_ema(b5["close"], 9).iloc[-1])
        ema21 = float(_ema(b5["close"], 21).iloc[-1])
        bull_5m = c5 > vwap and ema9 > ema21
        bear_5m = c5 < vwap and ema9 < ema21

        # 15m momentum
        c15 = float(b15["close"].iloc[-1])
        ema9_15 = float(_ema(b15["close"], 9).iloc[-1])
        ema21_15 = float(_ema(b15["close"], 21).iloc[-1])
        bull_15m = c15 > ema9_15 > ema21_15
        bear_15m = c15 < ema9_15 < ema21_15

        if not ((bull_5m and bull_15m) or (bear_5m and bear_15m)):
            return self._neutral("5M_15M_CONFLICT", now_ist, ihash)

        direction = "BULLISH" if bull_5m else "BEARISH"

        # 1h & 1D positional alignment
        ema20_1h = float(_ema(b1h["close"], 20).iloc[-1])
        ema50_1h = float(_ema(b1h["close"], 50).iloc[-1])
        c1h = float(b1h["close"].iloc[-1])
        h1_aligned = (c1h > ema20_1h > ema50_1h) if direction == "BULLISH" else (c1h < ema20_1h < ema50_1h)

        adx_1d = float(_adx(b1d, 14).iloc[-1])
        ema20_1d = float(_ema(b1d["close"], 20).iloc[-1])
        c1d = float(b1d["close"].iloc[-1])
        st_1d = _supertrend_direction(b1d, 10, 3.0)
        atr_1d = float(_atr(b1d, 14).iloc[-1])

        d1_aligned = (
            adx_1d >= self.adx_positional
            and ((c1d > ema20_1d and st_1d == 1) if direction == "BULLISH" else (c1d < ema20_1d and st_1d == -1))
        )

        # Opposing OI wall check (within 0.5 * Daily ATR)
        near_wall = False
        if direction == "BULLISH" and snap.call_wall is not None and (snap.call_wall - c5) < 0.5 * atr_1d:
            near_wall = True
        if direction == "BEARISH" and snap.put_wall is not None and (c5 - snap.put_wall) < 0.5 * atr_1d:
            near_wall = True

        if d1_aligned and h1_aligned and not near_wall:
            conf = min(0.95, 0.65 + (adx_1d - self.adx_positional) * 0.01 + (adx_15m - self.adx_intraday) * 0.005)
            return GatewayVerdict(
                gateway_name="technical",
                direction=direction,
                horizon="POSITIONAL",
                confidence=round(max(0.65, conf), 3),
                conviction=None,
                veto=False,
                veto_reason=None,
                rationale=f"1D+1h+15m aligned {direction} (1D ADX={adx_1d:.1f}, 15m ADX={adx_15m:.1f})",
                generated_at=now_ist,
                expires_at=now_ist + timedelta(minutes=15),
                inputs_hash=ihash,
            )

        if adx_15m >= self.adx_intraday:
            conf = min(0.90, 0.60 + (adx_15m - self.adx_intraday) * 0.015)
            return GatewayVerdict(
                gateway_name="technical",
                direction=direction,
                horizon="INTRADAY",
                confidence=round(conf, 3),
                conviction=None,
                veto=False,
                veto_reason=None,
                rationale=f"5m+15m intraday momentum {direction} (15m ADX={adx_15m:.1f}, VWAP={vwap:.1f})",
                generated_at=now_ist,
                expires_at=now_ist + timedelta(minutes=15),
                inputs_hash=ihash,
            )

        return self._neutral(f"ADX_BELOW_INTRADAY:{adx_15m:.1f}", now_ist, ihash)
