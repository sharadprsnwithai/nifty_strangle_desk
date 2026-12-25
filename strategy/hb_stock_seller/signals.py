"""Zero-lookahead indicator signals and option contract selectors for HB Stock Seller."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from strategy.hb_stock_seller.models import HbStockSellerConfig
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
    hv20: float = 0.0


@dataclass(frozen=True)
class PutOptionCandidate:
    """Selected and liquidity-validated OTM monthly PE contract."""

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


@dataclass(frozen=True)
class BearCallSpreadCandidate:
    """Selected and liquidity-validated monthly NIFTY Bear Call Credit Spread."""

    underlying: str
    short_tsym: str
    long_tsym: str
    short_strike: float
    long_strike: float
    expiry: date
    dte_trading: int
    lot_size: int
    tick_size: float
    short_bid: float
    short_ask: float
    long_bid: float
    long_ask: float
    short_oi: int
    long_oi: int
    expected_credit_pts: float
    expected_credit_per_lot_rs: float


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
        df = df[df["trade_d"] < eval_date].reset_index(drop=True)

    return None if df.empty else df


def compute_daily_and_weekly_indicators(
    daily_records: Sequence[Dict[str, Any]],
    cfg: HbStockSellerConfig,
    eval_date: date,
    live_spot: Optional[float] = None,
) -> Optional[DailySignalSnapshot]:
    """Compute daily 20 EMA H/L band, 200 EMA, and strictly completed-week RSI(14)."""
    df = _prepare_daily_ohlc(daily_records, eval_date, live_spot=live_spot)
    if df is None or len(df) < max(cfg.ema_trend_period, 60):
        return None

    df["ema20_high"] = df["high"].ewm(span=cfg.ema_band_period, adjust=False).mean()
    df["ema20_low"] = df["low"].ewm(span=cfg.ema_band_period, adjust=False).mean()
    df["ema200"] = df["close"].ewm(span=cfg.ema_trend_period, adjust=False).mean()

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
    log_ret = np.log(completed_src["close"] / completed_src["close"].shift(1))
    hv20_series = log_ret.rolling(20, min_periods=10).std() * math.sqrt(252.0)
    raw_hv20 = float(hv20_series.iloc[-1]) if not hv20_series.empty and pd.notna(hv20_series.iloc[-1]) else 0.0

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
        hv20=round(raw_hv20, 4),
    )


def extract_raw_depth_quote(quote_payload: Dict[str, Any]) -> Tuple[float, float, float, int]:
    """Extract ``(raw_bid, raw_ask, last_price, open_interest)`` without LTP fallback."""
    if not isinstance(quote_payload, dict):
        return 0.0, 0.0, 0.0, 0
    raw_depth = quote_payload.get("depth")
    depth: Dict[str, Any] = raw_depth if isinstance(raw_depth, dict) else {}
    raw_buys = depth.get("buy")
    raw_sells = depth.get("sell")
    buys: List[Any] = raw_buys if isinstance(raw_buys, list) else []
    sells: List[Any] = raw_sells if isinstance(raw_sells, list) else []
    bid = float(buys[0].get("price", 0.0) or 0.0) if buys and isinstance(buys[0], dict) else 0.0
    ask = float(sells[0].get("price", 0.0) or 0.0) if sells and isinstance(sells[0], dict) else 0.0
    ltp = float(quote_payload.get("last_price", 0.0) or 0.0)
    oi = int(quote_payload.get("oi", 0) or 0)
    return bid, ask, ltp, oi


def extract_bid_ask_oi(quote_payload: Dict[str, Any]) -> Tuple[float, float, int]:
    """Extract ``(best_bid, best_ask, open_interest)`` with LTP fallback for missing book."""
    bid, ask, ltp, oi = extract_raw_depth_quote(quote_payload)
    if bid <= 0.0 and ltp > 0.0:
        bid = ltp
    if ask <= 0.0 and ltp > 0.0:
        ask = ltp
    return bid, ask, oi


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _black_76_option_price(
    spot: float,
    strike: float,
    dte_days: float,
    iv: float,
    opt_type: str = "PE",
    r: float = 0.065,
) -> float:
    """Compute theoretical Black-76 option price for 'CE' or 'PE' using stdlib math."""
    t = max(dte_days / 252.0, 1e-5)
    sigma = max(iv, 0.01)
    disc = math.exp(-r * t)
    denom = sigma * math.sqrt(t)
    d1 = (math.log(spot / strike) + 0.5 * sigma * sigma * t) / denom
    d2 = d1 - denom
    if opt_type.upper() == "CE":
        price = disc * (spot * _norm_cdf(d1) - strike * _norm_cdf(d2))
    else:
        price = disc * (strike * _norm_cdf(-d2) - spot * _norm_cdf(-d1))
    return max(0.05, round(float(price), 2))


def estimate_option_iv(
    spot: float,
    strike: float,
    dte_trading: float,
    price: float,
    opt_type: str = "PE",
    r: float = 0.065,
) -> float:
    """Solve Black-76 implied volatility via bounded bisection."""
    if spot <= 0 or strike <= 0 or dte_trading <= 0 or price <= 0:
        return 0.0
    lo, hi = 0.01, 2.0
    if price <= _black_76_option_price(spot, strike, dte_trading, lo, opt_type=opt_type, r=r):
        return lo
    if price >= _black_76_option_price(spot, strike, dte_trading, hi, opt_type=opt_type, r=r):
        return hi
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        if _black_76_option_price(spot, strike, dte_trading, mid, opt_type=opt_type, r=r) < price:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 4)


def estimate_put_iv(
    spot: float,
    strike: float,
    dte_trading: float,
    price: float,
    r: float = 0.065,
) -> float:
    """Solve Black-76 implied volatility for a put option via bounded bisection."""
    return estimate_option_iv(spot, strike, dte_trading, price, opt_type="PE", r=r)


def _check_quote_liquidity(
    payload: Dict[str, Any],
    max_spread_pct: float,
    min_oi: int,
    label: str = "",
) -> Tuple[Optional[Tuple[float, float, int]], Optional[str]]:
    bid, ask, oi = extract_bid_ask_oi(payload)
    if bid <= 0 or ask <= 0 or ask < bid:
        return None, f"{label}invalid quote bid={bid} ask={ask}".strip()
    mid = 0.5 * (bid + ask)
    spread_pct = (ask - bid) / mid if mid > 0 else 1.0
    if max_spread_pct > 0 and spread_pct > max_spread_pct:
        return None, f"{label}wide spread {spread_pct * 100:.2f}% > {max_spread_pct * 100:.2f}%".strip()
    if min_oi > 0 and oi < min_oi:
        return None, f"{label}low OI {oi} < {min_oi}".strip()
    return (bid, ask, oi), None


def select_4otm_put_contract(
    nfo_instruments: Sequence[Dict[str, Any]],
    underlying: str,
    spot: float,
    today_date: date,
    cfg: HbStockSellerConfig,
    quote_lookup: Dict[str, Any] | Any,
) -> Tuple[Optional[PutOptionCandidate], Optional[str]]:
    """Select and liquidity-check the OTM monthly PE contract for `underlying`."""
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
    _, chosen_strike, chosen_inst = min(exp_strikes, key=lambda r: (abs(r[1] - target_strike), -r[1]))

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
    liq, err = _check_quote_liquidity(payload, cfg.max_spread_pct, cfg.min_oi)
    if liq is None:
        return None, err
    bid, ask, oi = liq
    mid = 0.5 * (bid + ask)
    spread_pct = (ask - bid) / mid if mid > 0 else 1.0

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


def select_nifty_bear_call_spread(
    nfo_instruments: Sequence[Dict[str, Any]],
    spot: float,
    today_date: date,
    cfg: HbStockSellerConfig,
    quote_lookup: Dict[str, Any] | Any,
) -> Tuple[Optional[BearCallSpreadCandidate], Optional[str]]:
    """Select and liquidity-check a monthly OTM Bear Call Credit Spread on `cfg.bear_underlying`."""
    u_norm = cfg.bear_underlying.split(":")[-1].strip().upper()
    if spot <= 0:
        return None, "invalid index spot"

    ce_rows: List[Tuple[date, float, Dict[str, Any]]] = []
    expiries_by_ym: Dict[Tuple[int, int], date] = {}
    for inst in nfo_instruments:
        if str(inst.get("name", "")).strip().upper() != u_norm:
            continue
        if str(inst.get("instrument_type", "")).strip().upper() != "CE":
            continue
        exp = _parse_date(inst.get("expiry"))
        if exp is None or exp < today_date:
            continue
        raw_k = inst.get("strike")
        if raw_k is None:
            continue
        ce_rows.append((exp, float(raw_k), inst))
        ym = (exp.year, exp.month)
        if ym not in expiries_by_ym or exp > expiries_by_ym[ym]:
            expiries_by_ym[ym] = exp

    if not ce_rows:
        return None, f"no {u_norm} CE contracts found"

    # Pick earliest *monthly* expiry (latest expiry within each calendar month) meeting min DTE
    monthly_candidates = [
        exp for exp in expiries_by_ym.values()
        if int(np.busday_count(today_date, exp)) >= cfg.bear_min_entry_dte
    ]
    if not monthly_candidates:
        return None, f"no {u_norm} monthly CE expiry with DTE >= {cfg.bear_min_entry_dte}"

    target_expiry = min(monthly_candidates)
    dte_trading = int(np.busday_count(today_date, target_expiry))
    exp_strikes = [r for r in ce_rows if r[0] == target_expiry]
    if len(exp_strikes) < 2:
        return None, "insufficient strikes on monthly expiry"

    target_short_k = spot * (1.0 + cfg.bear_short_otm_pct)
    _, short_strike, short_inst = min(exp_strikes, key=lambda r: (abs(r[1] - target_short_k), -r[1]))
    long_pool = [r for r in exp_strikes if r[1] > short_strike]
    if not long_pool:
        return None, f"no CE protection wing above short strike {short_strike:.0f}"

    target_long_k = spot * (1.0 + cfg.bear_long_otm_pct)
    _, long_strike, long_inst = min(long_pool, key=lambda r: (abs(r[1] - target_long_k), r[1]))

    short_tsym_raw = str(short_inst.get("tradingsymbol", "")).strip()
    long_tsym_raw = str(long_inst.get("tradingsymbol", "")).strip()
    if not short_tsym_raw or not long_tsym_raw:
        return None, "missing tradingsymbol on spread legs"
    short_sym = short_tsym_raw if short_tsym_raw.startswith("NFO:") else f"NFO:{short_tsym_raw}"
    long_sym = long_tsym_raw if long_tsym_raw.startswith("NFO:") else f"NFO:{long_tsym_raw}"
    lot_size = int(short_inst.get("lot_size") or 75)
    tick_size = float(short_inst.get("tick_size") or 0.05)

    raw_quotes = quote_lookup([short_sym, long_sym]) if callable(quote_lookup) else quote_lookup
    quotes: Dict[str, Any] = raw_quotes if isinstance(raw_quotes, dict) else {}
    s_pay = quotes.get(short_sym) or quotes.get(short_tsym_raw)
    l_pay = quotes.get(long_sym) or quotes.get(long_tsym_raw)

    s_liq, s_err = _check_quote_liquidity(
        s_pay if isinstance(s_pay, dict) else {}, cfg.bear_max_spread_pct, cfg.bear_min_oi, label="short leg: "
    )
    if s_liq is None:
        return None, s_err
    l_liq, l_err = _check_quote_liquidity(
        l_pay if isinstance(l_pay, dict) else {}, cfg.bear_max_spread_pct, cfg.bear_min_oi, label="long leg: "
    )
    if l_liq is None:
        return None, l_err

    s_bid, s_ask, s_oi = s_liq
    l_bid, l_ask, l_oi = l_liq
    net_credit_pts = round(s_bid - l_ask, 2)
    if net_credit_pts < cfg.bear_min_credit_pts:
        return None, f"low spread credit {net_credit_pts:.2f} pts < {cfg.bear_min_credit_pts:.2f}"

    return BearCallSpreadCandidate(
        underlying=u_norm,
        short_tsym=short_sym,
        long_tsym=long_sym,
        short_strike=float(short_strike),
        long_strike=float(long_strike),
        expiry=target_expiry,
        dte_trading=dte_trading,
        lot_size=lot_size,
        tick_size=tick_size,
        short_bid=round(s_bid, 2),
        short_ask=round(s_ask, 2),
        long_bid=round(l_bid, 2),
        long_ask=round(l_ask, 2),
        short_oi=s_oi,
        long_oi=l_oi,
        expected_credit_pts=net_credit_pts,
        expected_credit_per_lot_rs=round(net_credit_pts * lot_size, 2),
    ), None


def evaluate_nifty_ema_state(
    nifty_records: Sequence[Dict[str, Any]],
    eval_date: date,
    live_nifty_spot: Optional[float] = None,
    fast_period: int = 20,
    slow_period: int = 50,
) -> Tuple[float, float, float]:
    """Return ``(nifty_spot, nifty_ema20, nifty_ema50)`` cleanly without lookahead."""
    df = _prepare_daily_ohlc(nifty_records, eval_date, live_spot=live_nifty_spot)
    if df is None or len(df) < slow_period:
        spot = float(live_nifty_spot or 0.0)
        return spot, 0.0, 0.0
    ema20 = float(df["close"].ewm(span=fast_period, adjust=False).mean().iloc[-1])
    ema50 = float(df["close"].ewm(span=slow_period, adjust=False).mean().iloc[-1])
    spot = float(df["close"].iloc[-1])
    return round(spot, 2), round(ema20, 2), round(ema50, 2)


def evaluate_nifty_ema50_gate(
    nifty_records: Sequence[Dict[str, Any]],
    eval_date: date,
    live_nifty_spot: Optional[float] = None,
    ema_period: int = 50,
) -> Tuple[bool, float, float]:
    """Return ``(allowed, nifty_spot, nifty_ema50)``; blocks bull puts when NIFTY <= EMA50."""
    spot, _, ema50 = evaluate_nifty_ema_state(
        nifty_records, eval_date, live_nifty_spot=live_nifty_spot, slow_period=ema_period
    )
    if ema50 <= 0.0:
        return True, spot, 0.0
    return (spot > ema50), spot, ema50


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
