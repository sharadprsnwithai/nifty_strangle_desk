"""Zero-lookahead Weekly RSI(14)>50 + 20 EMA H/L Band + 200 EMA signals and 4%-OTM Put selector."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from strategy.hb_put_seller.models import HbPutSellerConfig
from strategy.indicators import compute_rsi14

_IST = ZoneInfo("Asia/Kolkata")
INDIA_VIX_TOKEN = 264969
NIFTY_50_SYMBOL = "NSE:NIFTY 50"
INDIA_VIX_SYMBOL = "NSE:INDIA VIX"


@dataclass(frozen=True)
class DailySignalSnapshot:
    """Evaluated technical state for one stock on eval_date."""

    symbol: str
    spot: float
    ema20_high: float
    ema20_low: float
    ema200: float
    weekly_rsi: float
    entry_signal: bool
    exit_signal: bool
    rank_score: float


@dataclass(frozen=True)
class PutOptionCandidate:
    """Selected and liquidity-validated 4%-OTM monthly PE contract."""

    underlying: str
    opt_tsym: str
    strike: float
    expiry: date
    dte_trading: int
    lot_size: int
    tick_size: float
    bid: float
    ask: float
    mid: float
    oi: int
    spread_pct: float
    expected_credit_rs: float


def _parse_date(raw: Any) -> Optional[date]:
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    if isinstance(raw, str) and len(raw.strip()) >= 10:
        try:
            return date.fromisoformat(raw.strip()[:10])
        except ValueError:
            return None
    return None


def _prepare_daily_ohlc(
    daily_records: Sequence[Dict[str, Any]],
    eval_date: date,
    live_spot: Optional[float] = None,
) -> Optional[pd.DataFrame]:
    """Normalize daily OHLC records to IST trade dates with optional intraday live bar."""
    if not daily_records:
        return None
    df = pd.DataFrame(daily_records)
    if df.empty or not {"date", "open", "high", "low", "close"}.issubset(df.columns):
        return None

    dts = pd.to_datetime(df["date"])
    if dts.dt.tz is not None:
        dts = dts.dt.tz_convert(_IST).dt.tz_localize(None)
    df["d"] = dts.dt.normalize().astype("datetime64[ns]")
    df["trade_d"] = df["d"].dt.date
    df = df.sort_values("d").drop_duplicates(subset=["trade_d"]).reset_index(drop=True)

    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)

    if live_spot is not None and live_spot > 0:
        if df["trade_d"].iloc[-1] < eval_date:
            new_row = {
                "d": pd.Timestamp(eval_date).as_unit("ns"),
                "trade_d": eval_date,
                "open": float(live_spot),
                "high": float(live_spot),
                "low": float(live_spot),
                "close": float(live_spot),
            }
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        elif df["trade_d"].iloc[-1] == eval_date:
            idx_last = df.index[-1]
            df.loc[idx_last, "close"] = float(live_spot)
            df.loc[idx_last, "high"] = max(float(df.loc[idx_last, "high"]), float(live_spot))
            df.loc[idx_last, "low"] = min(float(df.loc[idx_last, "low"]), float(live_spot))
    else:
        # Strict completed-bar mode: drop any still-forming candle for eval_date
        df = df[df["trade_d"] < eval_date].reset_index(drop=True)

    return None if df.empty else df


def compute_daily_and_weekly_indicators(
    daily_records: Sequence[Dict[str, Any]],
    cfg: HbPutSellerConfig,
    eval_date: date,
    live_spot: Optional[float] = None,
) -> Optional[DailySignalSnapshot]:
    """Compute daily 20 EMA H/L band, 200 EMA, and strictly completed-week RSI(14).

    When ``live_spot`` is provided and ``eval_date`` is not yet in ``daily_records``,
    appends a synthetic intraday close bar for ``eval_date`` while keeping weekly RSI
    strictly sourced from weeks completed prior to ``eval_date`` (zero lookahead).
    """
    df = _prepare_daily_ohlc(daily_records, eval_date, live_spot=live_spot)
    if df is None or len(df) < max(cfg.ema_trend_period, 60):
        return None

    df["ema20_high"] = df["high"].ewm(span=cfg.ema_band_period, adjust=False).mean()
    df["ema20_low"] = df["low"].ewm(span=cfg.ema_band_period, adjust=False).mean()
    df["ema200"] = df["close"].ewm(span=cfg.ema_trend_period, adjust=False).mean()

    # Completed weekly bars strictly prior to eval_date
    completed_src = df[df["trade_d"] < eval_date]
    if completed_src.empty:
        return None
    w_df = (
        completed_src.set_index("d")
        .resample("W-FRI")
        .agg(w_close=("close", "last"), last_d=("trade_d", "max"))
        .dropna(subset=["w_close", "last_d"])
        .reset_index(drop=True)
    )
    # Drop trailing week if it has not ended yet (only weeks strictly prior to current week's Friday,
    # or already completed because eval_date > last_d; since completed_src < eval_date, check if
    # eval_date is in a *new* week after last_d's week or last_d is Friday).
    cur_monday = eval_date - pd.Timedelta(days=eval_date.weekday())
    w_df = w_df[w_df["last_d"] < cur_monday].reset_index(drop=True)
    if len(w_df) < cfg.rsi_period:
        return None

    w_df["w_rsi"] = compute_rsi14(w_df["w_close"], cfg.rsi_period)
    latest_w_rsi = float(w_df["w_rsi"].iloc[-1])

    latest = df[df["trade_d"] <= eval_date].iloc[-1]
    spot = float(latest["close"])
    ema20_h = float(latest["ema20_high"])
    ema20_l = float(latest["ema20_low"])
    ema200 = float(latest["ema200"])

    entry_ok = (latest_w_rsi > cfg.rsi_threshold) and (spot > ema20_h) and (spot > ema200)
    exit_ok = spot < ema20_l
    rank_score = (spot / ema200 - 1.0) if ema200 > 0 else 0.0

    return DailySignalSnapshot(
        symbol="",
        spot=round(spot, 2),
        ema20_high=round(ema20_h, 2),
        ema20_low=round(ema20_l, 2),
        ema200=round(ema200, 2),
        weekly_rsi=round(latest_w_rsi, 2),
        entry_signal=entry_ok,
        exit_signal=exit_ok,
        rank_score=round(rank_score, 6),
    )


def extract_bid_ask_oi(quote_payload: Dict[str, Any]) -> Tuple[float, float, int]:
    """Extract (best_bid, best_ask, open_interest) from a Kite quote dictionary."""
    if not isinstance(quote_payload, dict):
        return 0.0, 0.0, 0
    raw_depth = quote_payload.get("depth")
    depth: Dict[str, Any] = raw_depth if isinstance(raw_depth, dict) else {}
    raw_buys = depth.get("buy")
    raw_sells = depth.get("sell")
    buys: List[Any] = raw_buys if isinstance(raw_buys, list) else []
    sells: List[Any] = raw_sells if isinstance(raw_sells, list) else []
    bid = float(buys[0].get("price", 0.0) or 0.0) if buys and isinstance(buys[0], dict) else 0.0
    ask = float(sells[0].get("price", 0.0) or 0.0) if sells and isinstance(sells[0], dict) else 0.0
    ltp = float(quote_payload.get("last_price", 0.0) or 0.0)
    if bid <= 0.0 and ltp > 0.0:
        bid = ltp
    if ask <= 0.0 and ltp > 0.0:
        ask = ltp
    oi = int(quote_payload.get("oi", 0) or 0)
    return bid, ask, oi


def select_4otm_put_contract(
    nfo_instruments: Sequence[Dict[str, Any]],
    underlying: str,
    spot: float,
    today_date: date,
    cfg: HbPutSellerConfig,
    quote_lookup: Dict[str, Any] | Any,
) -> Tuple[Optional[PutOptionCandidate], Optional[str]]:
    """Select and liquidity-check the 4%-OTM monthly PE contract for `underlying`.

    ``quote_lookup`` may be a callable ``quote(list[str]) -> dict`` or a pre-fetched quote dict.
    Returns ``(PutOptionCandidate, None)`` or ``(None, rejection_reason)``.
    """
    u_norm = underlying.split(":")[-1].strip().upper()
    if spot <= 0:
        return None, "invalid spot"

    pe_rows: List[Tuple[date, float, Dict[str, Any]]] = []
    for inst in nfo_instruments:
        if str(inst.get("name", "")).strip().upper() != u_norm:
            continue
        if str(inst.get("instrument_type", "")).strip().upper() != "PE":
            continue
        exp = _parse_date(inst.get("expiry"))
        if exp is None or exp < today_date:
            continue
        dte_t = int(np.busday_count(today_date, exp))
        if dte_t < cfg.min_entry_dte:
            continue
        raw_k = inst.get("strike")
        if raw_k is None:
            continue
        pe_rows.append((exp, float(raw_k), inst))

    if not pe_rows:
        return None, f"no PE expiry with DTE >= {cfg.min_entry_dte}"

    target_expiry = min(r[0] for r in pe_rows)
    dte_trading = int(np.busday_count(today_date, target_expiry))
    exp_strikes = [r for r in pe_rows if r[0] == target_expiry]
    target_strike = spot * (1.0 - cfg.otm_pct)
    _, chosen_strike, chosen_inst = min(
        exp_strikes,
        key=lambda r: (abs(r[1] - target_strike), -r[1]),
    )

    tsym = str(chosen_inst.get("tradingsymbol", "")).strip()
    if not tsym:
        return None, "missing tradingsymbol"
    nfo_sym = tsym if tsym.startswith("NFO:") else f"NFO:{tsym}"
    lot_size = int(chosen_inst.get("lot_size") or 1)
    tick_size = float(chosen_inst.get("tick_size") or 0.05)

    raw_quotes = quote_lookup([nfo_sym]) if callable(quote_lookup) else quote_lookup
    quotes: Dict[str, Any] = raw_quotes if isinstance(raw_quotes, dict) else {}
    raw_payload = quotes.get(nfo_sym) or quotes.get(tsym)
    payload: Dict[str, Any] = raw_payload if isinstance(raw_payload, dict) else {}
    bid, ask, oi = extract_bid_ask_oi(payload)
    if bid <= 0 or ask <= 0 or ask < bid:
        return None, f"invalid quote bid={bid} ask={ask}"

    mid = 0.5 * (bid + ask)
    spread_pct = (ask - bid) / mid if mid > 0 else 1.0
    if cfg.max_spread_pct > 0 and spread_pct > cfg.max_spread_pct:
        return None, f"wide spread {spread_pct*100:.2f}% > {cfg.max_spread_pct*100:.2f}%"
    if cfg.min_oi > 0 and oi < cfg.min_oi:
        return None, f"low OI {oi} < {cfg.min_oi}"

    expected_credit_rs = bid * lot_size * cfg.lots_per_stock
    if cfg.min_credit_rs > 0 and expected_credit_rs < cfg.min_credit_rs:
        return None, f"low credit Rs {expected_credit_rs:.0f} < Rs {cfg.min_credit_rs:.0f}"

    return PutOptionCandidate(
        underlying=u_norm,
        opt_tsym=nfo_sym,
        strike=float(chosen_strike),
        expiry=target_expiry,
        dte_trading=dte_trading,
        lot_size=lot_size,
        tick_size=tick_size,
        bid=round(bid, 2),
        ask=round(ask, 2),
        mid=round(mid, 2),
        oi=oi,
        spread_pct=round(spread_pct, 4),
        expected_credit_rs=round(expected_credit_rs, 2),
    ), None


def evaluate_nifty_ema50_gate(
    nifty_records: Sequence[Dict[str, Any]],
    eval_date: date,
    live_nifty_spot: Optional[float] = None,
    ema_period: int = 50,
) -> Tuple[bool, float, float]:
    """Return ``(allowed, nifty_spot, nifty_ema50)``; blocks puts when NIFTY <= EMA50."""
    df = _prepare_daily_ohlc(nifty_records, eval_date, live_spot=live_nifty_spot)
    if df is None or len(df) < ema_period:
        return True, float(live_nifty_spot or 0.0), 0.0
    ema50 = float(df["close"].ewm(span=ema_period, adjust=False).mean().iloc[-1])
    spot = float(df["close"].iloc[-1])
    return (spot > ema50), round(spot, 2), round(ema50, 2)


def evaluate_vix_spike_gate(
    vix_records: Sequence[Dict[str, Any]],
    eval_date: date,
    live_vix: Optional[float] = None,
    max_level: float = 22.0,
    spike_ratio: float = 1.15,
    ma_window: int = 5,
) -> Tuple[bool, float, float]:
    """Return ``(allowed, current_vix, vix_ma5)`` using strictly prior completed VIX closes."""
    prior_df = _prepare_daily_ohlc(vix_records, eval_date, live_spot=None)
    vix_ma5 = float(prior_df["close"].tail(ma_window).mean()) if (prior_df is not None and not prior_df.empty) else 0.0
    if live_vix is not None and live_vix > 0:
        cur_vix = float(live_vix)
    elif prior_df is not None and not prior_df.empty:
        cur_vix = float(prior_df["close"].iloc[-1])
    else:
        return True, 0.0, 0.0

    over_abs = max_level > 0 and cur_vix > max_level
    over_spike = spike_ratio > 0 and vix_ma5 > 0 and cur_vix > (vix_ma5 * spike_ratio)
    return (not (over_abs or over_spike)), round(cur_vix, 2), round(vix_ma5, 2)
