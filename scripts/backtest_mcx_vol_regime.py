"""MCX Volatility-Regime Options Strategy Backtest (v1.0.0).

Implements Sections 1-9 of the MCX Volatility-Regime Options Strategy Spec:
- §2: Supported instruments (CRUDEOIL, NATURALGAS, GOLDM) & rollover (< 3 trading days -> EXP_1)
- §3: Session VWAP (09:00 IST reset), Evening OR (17:00-18:00 IST), CBR, IVR
- §4: 6-state machine (S0_IDLE .. S5_DONE) with S4_EVENT_PAUSE macro blackout
- §5: Pre-trade gates (§5.1), Regime A/B/C routing (§5.2), Liquidity gate (§5.3)
- §6: Underlying-based SL/TP (§6.1) & US-DST-aware session time stop (§6.2)
- §7: 1% equity risk sizing, 40% margin cap, -2.5% daily circuit breaker
- §9: Exact MCX per-order fee schedule (§9.2) & tick/impact/vol-multiplier fills (§9.3)
"""
from __future__ import annotations

import argparse
import calendar
import json
import logging
import math
import sys
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from tabulate import tabulate

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from strategy.options_model import black_76_price, compute_fractional_dte

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("backtest.mcx_vol_regime")

_IST = ZoneInfo("Asia/Kolkata")
_NY = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class McxInstrumentSpec:
    symbol: str
    lot_size: int
    tick_size: float
    max_allowed_spread: float
    strike_step: float


MCX_SPECS: Dict[str, McxInstrumentSpec] = {
    "CRUDEOIL": McxInstrumentSpec("CRUDEOIL", lot_size=100, tick_size=1.00, max_allowed_spread=2.00, strike_step=50.0),
    "NATURALGAS": McxInstrumentSpec("NATURALGAS", lot_size=1250, tick_size=0.10, max_allowed_spread=0.40, strike_step=5.0),
    # GOLDM prices in cache are per 10g; 100g contract = 10x quoted price
    "GOLDM": McxInstrumentSpec("GOLDM", lot_size=10, tick_size=1.00, max_allowed_spread=15.00, strike_step=500.0),
}


def ceil_to_tick(price: float, tick: float) -> float:
    return round(math.ceil((price - 1e-9) / tick) * tick, 6)


def floor_to_tick(price: float, tick: float) -> float:
    return round(math.floor((price + 1e-9) / tick) * tick, 6)


def compute_order_charges(
    side: str,
    fill_price: float,
    lot_size: int,
    lots: int,
    pct_cap_brokerage: bool = False,
) -> Dict[str, float]:
    """§9.2 Exact MCX per-order fee calculation."""
    turnover = float(fill_price) * int(lot_size) * int(lots)
    brokerage = min(0.0003 * turnover, 20.00) if pct_cap_brokerage else 20.00
    side_u = side.upper()
    ctt = round(0.0005 * turnover, 0) if side_u == "SELL" else 0.0
    exch = 0.000418 * turnover
    sebi = 0.000001 * turnover
    stamp = round(0.00003 * turnover, 0) if side_u == "BUY" else 0.0
    gst = 0.18 * (brokerage + exch + sebi)
    total = round(brokerage + ctt + exch + sebi + stamp + gst, 2)
    return {
        "turnover": round(turnover, 2),
        "brokerage": round(brokerage, 2),
        "ctt": float(ctt),
        "exch": round(exch, 2),
        "sebi": round(sebi, 2),
        "stamp": float(stamp),
        "gst": round(gst, 2),
        "total": total,
    }


def compute_fill_price(
    side: str,
    bid: float,
    ask: float,
    tick_size: float,
    lots: int,
    lambda_vol: float = 1.0,
) -> float:
    """§9.3 Realistic MCX slippage & fill model."""
    mid = 0.5 * (bid + ask)
    spread = max(0.0, ask - bid)
    s_spread = 0.5 * spread
    s_impact = tick_size * ((max(1, lots) - 1) // 5)
    slip = lambda_vol * (s_spread + s_impact)
    if side.upper() == "BUY":
        return ceil_to_tick(mid + slip, tick_size)
    return max(tick_size, floor_to_tick(mid - slip, tick_size))


def is_us_dst(d: date) -> bool:
    """§6.2 US DST active from 2nd Sunday in March to 1st Sunday in November."""
    mar1 = date(d.year, 3, 1)
    first_sun_mar = mar1 + timedelta(days=(6 - mar1.weekday()) % 7)
    dst_start = first_sun_mar + timedelta(days=7)
    nov1 = date(d.year, 11, 1)
    dst_end = nov1 + timedelta(days=(6 - nov1.weekday()) % 7)
    return dst_start <= d < dst_end


def resolve_mcx_monthly_expiry(d: date) -> date:
    """Resolve front-month expiry (>= 3 trading days away, else next month)."""
    def _last_biz_day(yr: int, mo: int) -> date:
        last = date(yr, mo, calendar.monthrange(yr, mo)[1])
        while last.weekday() >= 5:
            last -= timedelta(days=1)
        return last

    exp0 = _last_biz_day(d.year, d.month)
    # Count weekdays from d to exp0
    tdays = sum(1 for k in range((exp0 - d).days + 1) if (d + timedelta(days=k)).weekday() < 5)
    if tdays >= 3:
        return exp0
    ny, nm = (d.year + 1, 1) if d.month == 12 else (d.year, d.month + 1)
    return _last_biz_day(ny, nm)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _bs_delta(spot: float, strike: float, dte_days: float, iv: float, opt_type: str, r: float = 0.065) -> float:
    t = max(dte_days, 1e-4) / 252.0
    vol = max(iv, 1e-4)
    d1 = (math.log(max(spot, 1e-6) / max(strike, 1e-6)) + (0.5 * vol * vol) * t) / (vol * math.sqrt(t))
    if opt_type.upper() == "CE":
        return math.exp(-r * t) * _norm_cdf(d1)
    return math.exp(-r * t) * (_norm_cdf(d1) - 1.0)


def _select_strike_by_delta(
    spot: float,
    dte: float,
    iv: float,
    opt_type: str,
    target_abs_delta: float,
    spec: McxInstrumentSpec,
) -> float:
    atm = round(spot / spec.strike_step) * spec.strike_step
    best_k = atm
    best_err = 999.0
    for off in range(-12, 13):
        k = atm + off * spec.strike_step
        if k <= 0:
            continue
        d = abs(_bs_delta(spot, k, dte, iv, opt_type))
        err = abs(d - target_abs_delta)
        if err < best_err:
            best_err = err
            best_k = k
    return float(best_k)


def _synth_quote(
    spot: float,
    strike: float,
    dte: float,
    iv: float,
    opt_type: str,
    spec: McxInstrumentSpec,
) -> Tuple[float, float, float]:
    mid = max(spec.tick_size, black_76_price(spot, strike, dte, iv, 0.065, opt_type))
    spread = min(spec.max_allowed_spread, max(2.0 * spec.tick_size, round(mid * 0.008 / spec.tick_size) * spec.tick_size))
    bid = max(spec.tick_size, floor_to_tick(mid - 0.5 * spread, spec.tick_size))
    ask = ceil_to_tick(bid + spread, spec.tick_size)
    return bid, ask, 0.5 * (bid + ask)


def _load_econ_events(path: Path, symbol: str) -> List[datetime]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    events: List[datetime] = []
    for ev in data.get("events", []):
        syms = ev.get("symbols", [])
        if symbol not in syms and f"{symbol}M" not in syms:
            continue
        dt_local = datetime.fromisoformat(ev["local_time"]).replace(tzinfo=ZoneInfo(ev["timezone"]))
        events.append(dt_local.astimezone(_IST).replace(tzinfo=None))
    return sorted(events)


def run_mcx_vol_regime_backtest(
    df_15m: pd.DataFrame,
    symbol: str = "GOLDM",
    initial_equity: float = 1_000_000.0,
    econ_events: Optional[List[datetime]] = None,
    min_iv_history_days: int = 20,
) -> Dict[str, Any]:
    """Run deterministic v1.0.0 MCX Volatility-Regime backtest on 15m futures bars."""
    spec = MCX_SPECS[symbol]
    df = df_15m.copy()
    ts_col = "date" if "date" in df.columns else df.columns[0]
    df["dt"] = pd.to_datetime(df[ts_col])
    if df["dt"].dt.tz is not None:
        df["dt"] = df["dt"].dt.tz_convert(_IST).dt.tz_localize(None)
    df = df.sort_values("dt").drop_duplicates(subset=["dt"]).reset_index(drop=True)

    # Causal ATR14 on 15m bars
    prev_c = df["close"].astype(float).shift(1)
    df["tr"] = pd.concat(
        [
            df["high"].astype(float) - df["low"].astype(float),
            (df["high"].astype(float) - prev_c).abs(),
            (df["low"].astype(float) - prev_c).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr14"] = df["tr"].rolling(14, min_periods=14).mean()
    df["trade_date"] = df["dt"].dt.date

    # Causal rolling 20-day realized vol (annualized) -> daily 17:00 IV proxy
    daily_close = df.groupby("trade_date")["close"].last()
    daily_ret = daily_close.pct_change()
    daily_rv = (daily_ret.rolling(20, min_periods=10).std() * np.sqrt(252.0) * 1.05).shift(1).clip(0.10, 0.50)

    iv_hist: List[float] = []
    equity = float(initial_equity)
    trades: List[Dict[str, Any]] = []
    events = econ_events or []

    for t_date, day_df in df.groupby("trade_date", sort=True):
        day_df = day_df.sort_values("dt").copy()
        day_iv = float(daily_rv.get(t_date)) if not pd.isna(daily_rv.get(t_date)) else np.nan
        if not np.isnan(day_iv):
            iv_hist.append(day_iv)

        # §3.1 Session VWAP (reset 09:00)
        tp = (day_df["high"] + day_df["low"] + day_df["close"]) / 3.0
        vol = day_df["volume"].astype(float)
        if (vol > 0).any():
            day_df["vwap"] = (tp * vol).cumsum() / vol.cumsum().replace(0.0, np.nan)
            day_df["vwap"] = day_df["vwap"].ffill().fillna(tp)
        else:
            day_df["vwap"] = tp.expanding().mean()

        expiry = resolve_mcx_monthly_expiry(t_date)
        flatten_t = time(23, 25) if is_us_dst(t_date) else time(23, 0)

        state = "S0_IDLE"
        or_bars: List[pd.Series] = []
        or_high = or_low = 0.0
        ivr = 50.0
        regime = ""
        consec_inside = 0
        seen_break_low = False
        seen_break_high = False
        pause_until: Optional[datetime] = None
        last_event_time: Optional[datetime] = None

        # Active position state
        strat = ""
        legs: List[Dict[str, Any]] = []  # each: side, opt_type, strike, entry_fill
        lots = 0
        entry_dt: Optional[datetime] = None
        entry_net_cashflow = 0.0  # >0 for credit, <0 for debit
        entry_fees = 0.0
        day_start_equity = equity
        realized_day_pnl = 0.0

        def _active_event_near(ts: datetime) -> Optional[datetime]:
            for ev in events:
                if timedelta(0) <= (ev - ts) <= timedelta(minutes=15):
                    return ev
            return None

        def _mark_and_close(bar_row: pd.Series, ts: datetime, reason: str) -> None:
            nonlocal equity, realized_day_pnl, state
            dte_now = compute_fractional_dte(expiry, ts)
            spot_now = float(bar_row["open"])
            bar_range = float(bar_row["high"]) - float(bar_row["low"])
            atr_val = float(bar_row["atr14"]) if not pd.isna(bar_row["atr14"]) else 0.0
            in_resume = last_event_time is not None and timedelta(0) <= (ts - last_event_time) <= timedelta(minutes=30)
            is_sl_spike = reason == "SL_HIT" and atr_val > 0 and bar_range > 2.0 * atr_val
            lam = 1.50 if (in_resume or is_sl_spike) else 1.00

            sell_sum = 0.0
            buy_sum = 0.0
            exit_fees = 0.0
            for lg in legs:
                ex_side = "SELL" if lg["side"] == "BUY" else "BUY"
                bid, ask, _ = _synth_quote(spot_now, lg["strike"], dte_now, day_iv, lg["opt_type"], spec)
                ex_fill = compute_fill_price(ex_side, bid, ask, spec.tick_size, lots, lambda_vol=lam)
                chg = compute_order_charges(ex_side, ex_fill, spec.lot_size, lots)
                exit_fees += chg["total"]
                if lg["side"] == "SELL":
                    sell_sum += lg["entry_fill"]
                    buy_sum += ex_fill
                else:
                    buy_sum += lg["entry_fill"]
                    sell_sum += ex_fill

            gross = round((sell_sum - buy_sum) * spec.lot_size * lots, 2)
            total_fees = round(entry_fees + exit_fees, 2)
            net = round(gross - total_fees, 2)
            equity += net
            realized_day_pnl += net
            trades.append(
                {
                    "symbol": symbol,
                    "date": str(t_date),
                    "regime": regime,
                    "strategy": strat,
                    "lots": lots,
                    "ivr": round(ivr, 1),
                    "entry_time": entry_dt.strftime("%H:%M") if entry_dt else "",
                    "exit_time": ts.strftime("%H:%M"),
                    "exit_reason": reason,
                    "gross_pnl": gross,
                    "total_fees": total_fees,
                    "net_pnl": net,
                }
            )
            state = "S5_DONE"

        for i in range(len(day_df) - 1):
            row = day_df.iloc[i]
            next_row = day_df.iloc[i + 1]
            bar_close_dt = row["dt"].to_pydatetime() + timedelta(minutes=15)
            bar_t = bar_close_dt.time()
            next_open_dt = next_row["dt"].to_pydatetime()
            close_px = float(row["close"])
            vwap_px = float(row["vwap"])

            if state == "S5_DONE":
                break

            if state == "S0_IDLE":
                if bar_t >= time(17, 15) and bar_t <= time(18, 0):
                    state = "S1_OR_COLLECTION"
                    or_bars = [row]
                continue

            if state == "S1_OR_COLLECTION":
                if bar_t <= time(18, 0):
                    or_bars.append(row)
                if bar_t >= time(18, 0):
                    if len(or_bars) < 4 or np.isnan(day_iv) or len(iv_hist) < min_iv_history_days:
                        state = "S5_DONE"
                        continue
                    or_high = max(float(b["high"]) for b in or_bars)
                    or_low = min(float(b["low"]) for b in or_bars)
                    or_pct = (or_high - or_low) / max(close_px, 1e-6) * 100.0
                    if or_pct < 0.25 or or_pct > 3.50:
                        state = "S5_DONE"
                        continue
                    window = iv_hist[-252:]
                    iv_min, iv_max = min(window), max(window)
                    ivr = ((day_iv - iv_min) / max(iv_max - iv_min, 1e-6)) * 100.0
                    regime = "A" if ivr < 30.0 else ("B" if ivr <= 60.0 else "C")
                    state = "S2_REGIME_LOCKED"
                continue

            if state == "S4_EVENT_PAUSE":
                if bar_t >= time(21, 45):
                    state = "S5_DONE"
                elif pause_until is not None and bar_close_dt >= pause_until:
                    state = "S2_REGIME_LOCKED"
                continue

            if state == "S3_IN_POSITION":
                dte_c = compute_fractional_dte(expiry, bar_close_dt)
                # Mark-to-market at bar close
                close_cost = 0.0
                for lg in legs:
                    _, _, mid_p = _synth_quote(close_px, lg["strike"], dte_c, day_iv, lg["opt_type"], spec)
                    close_cost += mid_p if lg["side"] == "SELL" else -mid_p
                # For debit: entry_net_cashflow < 0, current value = -close_cost
                unrealized = (-entry_net_cashflow - close_cost) * spec.lot_size * lots if regime == "A" else (
                    (entry_net_cashflow - close_cost) * spec.lot_size * lots
                )
                est_exit_fee = entry_fees
                if (realized_day_pnl + unrealized - est_exit_fee) <= -0.025 * day_start_equity:
                    _mark_and_close(next_row, next_open_dt, "DAILY_CIRCUIT_BREAKER")
                    continue

                ev = _active_event_near(bar_close_dt)
                if ev is not None and regime in ("B", "C"):
                    last_event_time = ev
                    pause_until = ev + timedelta(minutes=15)
                    _mark_and_close(next_row, next_open_dt, "EVENT_PAUSE")
                    state = "S4_EVENT_PAUSE"
                    continue

                if bar_t >= flatten_t:
                    _mark_and_close(next_row, next_open_dt, "TIME_STOP")
                    continue

                # §6.1 SL / TP
                hit_reason = ""
                if strat == "A_LONG":
                    if close_px < or_high or close_px < vwap_px:
                        hit_reason = "SL_HIT"
                    elif -close_cost >= 1.80 * (-entry_net_cashflow):
                        hit_reason = "TP_HIT"
                elif strat == "A_SHORT":
                    if close_px > or_low or close_px > vwap_px:
                        hit_reason = "SL_HIT"
                    elif -close_cost >= 1.80 * (-entry_net_cashflow):
                        hit_reason = "TP_HIT"
                elif strat == "B_BULL":
                    short_k = legs[0]["strike"]
                    if close_px < short_k:
                        hit_reason = "SL_HIT"
                    elif close_cost <= 0.35 * entry_net_cashflow:
                        hit_reason = "TP_HIT"
                elif strat == "B_BEAR":
                    short_k = legs[0]["strike"]
                    if close_px > short_k:
                        hit_reason = "SL_HIT"
                    elif close_cost <= 0.35 * entry_net_cashflow:
                        hit_reason = "TP_HIT"
                elif strat == "C_NEUTRAL":
                    short_ce = legs[0]["strike"]
                    short_pe = legs[2]["strike"]
                    if close_px > short_ce or close_px < short_pe:
                        hit_reason = "SL_HIT"
                    elif close_cost <= 0.40 * entry_net_cashflow:
                        hit_reason = "TP_HIT"

                if hit_reason:
                    _mark_and_close(next_row, next_open_dt, hit_reason)
                continue

            # S2_REGIME_LOCKED
            if bar_t >= time(21, 45):
                state = "S5_DONE"
                continue
            ev = _active_event_near(bar_close_dt)
            if ev is not None:
                last_event_time = ev
                pause_until = ev + timedelta(minutes=15)
                state = "S4_EVENT_PAUSE"
                continue

            cbr = abs(close_px - float(row["open"])) / max(float(row["high"]) - float(row["low"]), 1e-6)
            if float(row["low"]) < or_low:
                seen_break_low = True
            if float(row["high"]) > or_high:
                seen_break_high = True
            if or_low <= close_px <= or_high:
                consec_inside += 1
            else:
                consec_inside = 0

            cand_strat = ""
            leg_specs: List[Tuple[str, str, float]] = []  # (side, opt_type, target_abs_delta)
            if regime == "A":
                if close_px > or_high and close_px > vwap_px and cbr >= 0.60:
                    cand_strat = "A_LONG"
                    leg_specs = [("BUY", "CE", 0.55)]
                elif close_px < or_low and close_px < vwap_px and cbr >= 0.60:
                    cand_strat = "A_SHORT"
                    leg_specs = [("BUY", "PE", 0.55)]
            elif regime == "B":
                if seen_break_low and close_px > or_low and close_px > vwap_px:
                    cand_strat = "B_BULL"
                    leg_specs = [("SELL", "PE", 0.40), ("BUY", "PE", 0.20)]
                elif seen_break_high and close_px < or_high and close_px < vwap_px:
                    cand_strat = "B_BEAR"
                    leg_specs = [("SELL", "CE", 0.40), ("BUY", "CE", 0.20)]
            elif regime == "C" and bar_t >= time(18, 30) and consec_inside >= 2:
                if abs(close_px - vwap_px) / max(close_px, 1e-6) <= 0.005:
                    cand_strat = "C_NEUTRAL"
                    leg_specs = [("SELL", "CE", 0.25), ("BUY", "CE", 0.10), ("SELL", "PE", 0.25), ("BUY", "PE", 0.10)]

            if not cand_strat:
                continue

            # Resolve strikes & compute fills at t+1 open
            next_spot = float(next_row["open"])
            dte_exec = compute_fractional_dte(expiry, next_open_dt)
            strikes: List[float] = []
            for idx, (_, ot, td) in enumerate(leg_specs):
                k = _select_strike_by_delta(next_spot, dte_exec, day_iv, ot, td, spec)
                # §8.2 Strike spacing gap guard
                if idx in (1, 3) and k == strikes[-1]:
                    k = k - spec.strike_step if ot == "PE" else k + spec.strike_step
                strikes.append(k)

            # Determine initial 1-lot quotes for sizing
            mids = []
            quotes = []
            for (_, ot, _), k in zip(leg_specs, strikes):
                b, a, m = _synth_quote(next_spot, k, dte_exec, day_iv, ot, spec)
                quotes.append((b, a))
                mids.append(m)

            if regime == "A":
                risk_unit = 0.50 * mids[0] * spec.lot_size
            elif regime == "B":
                wing = abs(strikes[0] - strikes[1])
                net_cred = max(1.0, mids[0] - mids[1])
                risk_unit = max(1.0, (wing - net_cred) * spec.lot_size)
            else:
                wing = max(abs(strikes[1] - strikes[0]), abs(strikes[2] - strikes[3]))
                net_cred = max(1.0, (mids[0] - mids[1]) + (mids[2] - mids[3]))
                risk_unit = max(1.0, (wing - net_cred) * spec.lot_size)

            lots = int((equity * 0.01) // risk_unit)
            if lots < 1:
                continue

            in_resume = last_event_time is not None and timedelta(0) <= (next_open_dt - last_event_time) <= timedelta(minutes=30)
            lam = 1.50 if in_resume else 1.00

            legs = []
            entry_net_cashflow = 0.0
            entry_fees = 0.0
            for (side, ot, _), k, (b, a) in zip(leg_specs, strikes, quotes):
                fill = compute_fill_price(side, b, a, spec.tick_size, lots, lambda_vol=lam)
                chg = compute_order_charges(side, fill, spec.lot_size, lots)
                entry_fees += chg["total"]
                entry_net_cashflow += fill if side == "SELL" else -fill
                legs.append({"side": side, "opt_type": ot, "strike": k, "entry_fill": fill})

            strat = cand_strat
            entry_dt = next_open_dt
            state = "S3_IN_POSITION"

    if not trades:
        return {"trades": [], "metrics": {"trades": 0, "net_pnl": 0.0}, "by_regime": pd.DataFrame()}

    tdf = pd.DataFrame(trades)
    wins = int((tdf["net_pnl"] > 0).sum())
    gw = float(tdf.loc[tdf["net_pnl"] > 0, "net_pnl"].sum())
    gl = abs(float(tdf.loc[tdf["net_pnl"] < 0, "net_pnl"].sum()))
    cum = np.cumsum(tdf["net_pnl"].values)
    max_dd = float(np.max(np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:] - cum))
    metrics = {
        "symbol": symbol,
        "trades": len(tdf),
        "wins": wins,
        "losses": len(tdf) - wins,
        "win_rate_pct": round(wins / len(tdf) * 100.0, 1),
        "gross_pnl": round(float(tdf["gross_pnl"].sum()), 2),
        "total_fees": round(float(tdf["total_fees"].sum()), 2),
        "net_pnl": round(float(tdf["net_pnl"].sum()), 2),
        "profit_factor": round(gw / gl, 2) if gl > 0 else 99.99,
        "max_drawdown": round(max_dd, 2),
        "final_equity": round(equity, 2),
    }
    by_regime = tdf.groupby("regime")["net_pnl"].agg(["count", "sum", "mean"]).reset_index()
    return {"trades": trades, "metrics": metrics, "by_regime": by_regime}


def main(args: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Backtest MCX Volatility-Regime Options Strategy (v1.0.0)")
    parser.add_argument("--data", type=Path, default=Path("data/mcx_goldm_15m.parquet"))
    parser.add_argument("--symbol", default="GOLDM", choices=list(MCX_SPECS.keys()))
    parser.add_argument("--equity", type=float, default=1_000_000.0)
    parser.add_argument("--events", type=Path, default=Path("data/macro_events.json"))
    parser.add_argument("--out-csv", type=Path, default=Path("data/mcx_goldm_vol_regime_trades.csv"))
    parsed = parser.parse_args(args)

    df = pd.read_parquet(parsed.data)
    events = _load_econ_events(parsed.events, parsed.symbol)
    res = run_mcx_vol_regime_backtest(df, symbol=parsed.symbol, initial_equity=parsed.equity, econ_events=events)

    print(f"\n=== MCX {parsed.symbol} Volatility-Regime v1.0.0 Backtest ===")
    print(tabulate([res["metrics"]], headers="keys", tablefmt="github", floatfmt=".2f"))
    if not res["by_regime"].empty:
        print("\n=== By Volatility Regime ===")
        print(tabulate(res["by_regime"], headers="keys", tablefmt="github", showindex=False, floatfmt=".2f"))

    if res["trades"]:
        tdf = pd.DataFrame(res["trades"])
        tdf["month"] = pd.to_datetime(tdf["date"]).dt.to_period("M").astype(str)
        m_df = tdf.groupby("month")["net_pnl"].agg(["count", "sum", "mean"]).reset_index()
        print("\n=== Month-by-Month PnL ===")
        print(tabulate(m_df, headers="keys", tablefmt="github", showindex=False, floatfmt=".2f"))
        parsed.out_csv.parent.mkdir(parents=True, exist_ok=True)
        tdf.to_csv(parsed.out_csv, index=False)
        logger.info("Saved %d trades to %s", len(tdf), parsed.out_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
