"""Deterministic Intraday Option-Buying Strategy Backtest (v1.1.0).

Implements the 5-state machine (S0-S4), 6-factor composite setup, expiry-day
adjustments, and risk/invalidation rules from the v1.1.0 specification.

Note on data availability:
- Historical 5m PCR and Advance-Decline constituent breadth are not present in
  the workspace's ``nifty_vix_5m.parquet``. When ``pcr`` or ``adv``/``dec``
  columns are absent, those two filters can be bypassed via
  ``require_pcr=False`` / ``require_breadth=False`` (or evaluated with synthetic
  columns in tests).
- When underlying ``volume`` is all-zero (index spot), session TWAP is used as
  the VWAP proxy.
"""
from __future__ import annotations

import argparse
import logging
import math
import sys
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tabulate import tabulate

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.backtest_orb_option_seller import resolve_nifty_weekly_expiry
from strategy.options_model import black_76_price, compute_fractional_dte
from strategy.orb_option_seller_desk import DEFAULT_LOT_SIZE

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("backtest.option_buying_v1")


@dataclass(frozen=True)
class OptionBuyingConfig:
    """Parameters matching the v1.1.0 JSON specification."""

    # Session
    session_open: time = time(9, 15)
    normal_warmup_minutes: int = 15
    normal_entry_cutoff: time = time(14, 45)
    normal_eod_exit: time = time(15, 15)
    normal_max_trades: int = 2

    # Core filters
    pcr_bull_min: float = 1.05
    pcr_bear_max: float = 0.95
    pcr_extreme_min: float = 0.40
    pcr_extreme_max: float = 1.80
    vwap_buffer_pct: float = 0.0
    ad_bull_min_ratio: float = 1.20
    ad_bear_max_ratio: float = 0.8333
    prem_min_gain_pct: float = 10.0
    prem_opposite_max_pct: float = 0.0
    prem_min_spread_pct: float = 15.0

    # IV regime
    iv_lookback_days: int = 60
    iv_min_pctile: float = 15.0
    iv_max_pctile: float = 80.0
    iv_min_intraday_chg_pct: float = -5.0
    iv_crush_exit_pct: float = -12.0

    # ATR & range expansion
    atr_period: int = 14
    atr_baseline_bars: int = 50
    bar_tr_mult_atr: float = 0.85
    atr_regime_mult: float = 1.00
    min_body_fraction: float = 0.50

    # Expiry day adjustments
    expiry_warmup_minutes: int = 20
    expiry_entry_cutoff: time = time(13, 30)
    expiry_eod_exit: time = time(14, 45)
    expiry_max_trades: int = 1
    expiry_pcr_bull_min: float = 1.10
    expiry_pcr_bear_max: float = 0.90
    expiry_pcr_extreme_min: float = 0.55
    expiry_pcr_extreme_max: float = 1.65
    expiry_vwap_buffer_pct: float = 0.05
    expiry_ad_bull_min_ratio: float = 1.35
    expiry_ad_bear_max_ratio: float = 0.74
    expiry_prem_min_gain_pct: float = 15.0
    expiry_prem_min_spread_pct: float = 22.0
    expiry_opt_sl_pct: float = 18.0
    expiry_opt_tgt_pct: float = 35.0
    expiry_max_hold_bars: int = 12
    expiry_max_daily_loss_inr: float = 3000.0

    # Execution & risk
    confirm_bars: int = 1
    opt_sl_pct: float = 25.0
    opt_tgt_pct: float = 50.0
    trail_activate_pct: float = 20.0
    trail_pct: float = 15.0
    max_hold_bars: int = 24
    invalid_vwap_buffer_pct: float = 0.05
    max_daily_loss_inr: float = 5000.0

    # Sizing & simulation
    lot_size: int = DEFAULT_LOT_SIZE
    risk_budget_per_trade_inr: float = 2500.0
    max_lots: int = 10
    slippage_per_share: float = 0.50
    r: float = 0.065
    fallback_iv: float = 0.13
    require_pcr: bool = True
    require_breadth: bool = True


def _calculate_option_buy_costs(
    entry_price: float,
    exit_price: float,
    quantity: int,
    slippage_per_share: float = 0.50,
) -> Dict[str, float]:
    """NSE F&O option-buying costs: STT on SELL (exit), stamp duty on BUY (entry)."""
    qty = abs(quantity)
    if qty == 0:
        return {"gross_pnl": 0.0, "total_costs": 0.0, "net_pnl": 0.0}
    gross_pnl = round((exit_price - entry_price) * qty, 2)
    buy_val = entry_price * qty
    sell_val = exit_price * qty
    brokerage = 40.0
    stt = sell_val * 0.001
    exch_fee = (buy_val + sell_val) * 0.000495
    sebi_fee = (buy_val + sell_val) * 0.000001
    stamp_duty = buy_val * 0.00003
    gst = 0.18 * (brokerage + exch_fee + sebi_fee)
    slippage = 2.0 * slippage_per_share * qty
    total_costs = round(brokerage + stt + exch_fee + sebi_fee + stamp_duty + gst + slippage, 2)
    return {
        "gross_pnl": gross_pnl,
        "total_costs": total_costs,
        "net_pnl": round(gross_pnl - total_costs, 2),
    }


def _atm_strike(spot: float) -> float:
    return float(math.floor(spot / 50.0 + 0.5) * 50.0)


def _compute_session_vwap(day_df: pd.DataFrame) -> pd.Series:
    tp = (day_df["high"] + day_df["low"] + day_df["close"]) / 3.0
    vol = day_df["volume"].astype(float) if "volume" in day_df.columns else pd.Series(0.0, index=day_df.index)
    if (vol > 0).any():
        cum_pv = (tp * vol).cumsum()
        cum_v = vol.cumsum().replace(0.0, np.nan)
        return (cum_pv / cum_v).ffill().fillna(tp)
    return tp.expanding().mean()


def _compute_metrics(trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not trades:
        return {
            "trades": 0,
            "days_traded": 0,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": 0.0,
            "gross_pnl": 0.0,
            "total_costs": 0.0,
            "net_pnl": 0.0,
            "profit_factor": 0.0,
            "max_drawdown": 0.0,
            "avg_net_per_trade": 0.0,
        }
    net_pnls = [float(t["net_pnl"]) for t in trades]
    gross_pnls = [float(t["gross_pnl"]) for t in trades]
    costs = [float(t["total_costs"]) for t in trades]
    wins = sum(1 for p in net_pnls if p > 0)
    losses = sum(1 for p in net_pnls if p <= 0)
    gross_win = sum(p for p in net_pnls if p > 0)
    gross_loss = abs(sum(p for p in net_pnls if p < 0))
    pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (99.99 if gross_win > 0 else 0.0)
    cum = np.cumsum(net_pnls)
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    max_dd = float(np.max(peak - cum)) if len(cum) > 0 else 0.0
    return {
        "trades": len(trades),
        "days_traded": len({t["date"] for t in trades}),
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round((wins / len(trades)) * 100.0, 1),
        "gross_pnl": round(sum(gross_pnls), 2),
        "total_costs": round(sum(costs), 2),
        "net_pnl": round(sum(net_pnls), 2),
        "profit_factor": pf,
        "max_drawdown": round(max_dd, 2),
        "avg_net_per_trade": round(sum(net_pnls) / len(trades), 2),
    }


def _build_monthly_breakdown(trades: List[Dict[str, Any]]) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame(
            columns=["month", "trades", "days", "wins", "losses", "win_pct", "gross_pnl", "costs", "net_pnl", "cum_net_pnl"]
        )
    df = pd.DataFrame(trades)
    df["month"] = pd.to_datetime(df["date"]).dt.to_period("M").astype(str)
    rows: List[Dict[str, Any]] = []
    cum_net = 0.0
    for month, grp in df.groupby("month", sort=True):
        n = len(grp)
        wins = int((grp["net_pnl"] > 0).sum())
        losses = int((grp["net_pnl"] <= 0).sum())
        gross = float(grp["gross_pnl"].sum())
        costs = float(grp["total_costs"].sum())
        net = float(grp["net_pnl"].sum())
        cum_net += net
        rows.append(
            {
                "month": month,
                "trades": n,
                "days": int(grp["date"].nunique()),
                "wins": wins,
                "losses": losses,
                "win_pct": round((wins / n) * 100.0, 1),
                "gross_pnl": round(gross, 2),
                "costs": round(costs, 2),
                "net_pnl": round(net, 2),
                "cum_net_pnl": round(cum_net, 2),
            }
        )
    return pd.DataFrame(rows)


def _eval_pcr_bias(pcr_val: float, is_expiry: bool, cfg: OptionBuyingConfig) -> str:
    if is_expiry:
        if cfg.expiry_pcr_bull_min < pcr_val <= cfg.expiry_pcr_extreme_max:
            return "CALL_BIAS"
        if cfg.expiry_pcr_extreme_min <= pcr_val < cfg.expiry_pcr_bear_max:
            return "PUT_BIAS"
        return "NEUTRAL"
    if cfg.pcr_bull_min < pcr_val <= cfg.pcr_extreme_max:
        return "CALL_BIAS"
    if cfg.pcr_extreme_min <= pcr_val < cfg.pcr_bear_max:
        return "PUT_BIAS"
    return "NEUTRAL"


def _eval_setup(
    row: pd.Series,
    prev_row: Optional[pd.Series],
    call_chg_pct: float,
    put_chg_pct: float,
    iv_pctile: float,
    iv_delta_pct: float,
    is_expiry: bool,
    has_pcr: bool,
    has_breadth: bool,
    cfg: OptionBuyingConfig,
) -> Tuple[bool, bool]:
    """Return (call_valid, put_valid) for bar t."""
    if prev_row is None:
        return False, False

    # E. IV Regime
    if not (cfg.iv_min_pctile <= iv_pctile <= cfg.iv_max_pctile and iv_delta_pct >= cfg.iv_min_intraday_chg_pct):
        return False, False

    # F. ATR & Range Expansion
    atr_n = float(row["atr_n"])
    atr_base = float(row["atr_base"])
    tr_val = float(row["tr"])
    if atr_n <= 0 or atr_base <= 0:
        return False, False
    if tr_val < cfg.bar_tr_mult_atr * atr_n or atr_n < cfg.atr_regime_mult * atr_base:
        return False, False

    hi, lo, op, cl = float(row["high"]), float(row["low"]), float(row["open"]), float(row["close"])
    rng = max(hi - lo, 1e-9)
    body_call_ok = (cl - op) >= cfg.min_body_fraction * rng and cl > float(prev_row["high"])
    body_put_ok = (op - cl) >= cfg.min_body_fraction * rng and cl < float(prev_row["low"])

    # A. PCR
    if has_pcr and cfg.require_pcr:
        bias = _eval_pcr_bias(float(row["pcr"]), is_expiry, cfg)
        pcr_call_ok = bias == "CALL_BIAS"
        pcr_put_ok = bias == "PUT_BIAS"
    elif not cfg.require_pcr:
        pcr_call_ok = pcr_put_ok = True
    else:
        return False, False

    # B. VWAP
    vwap = float(row["vwap"])
    vwap_buf = cfg.expiry_vwap_buffer_pct if is_expiry else cfg.vwap_buffer_pct
    vwap_call_ok = cl > vwap * (1.0 + vwap_buf / 100.0)
    vwap_put_ok = cl < vwap * (1.0 - vwap_buf / 100.0)

    # C. Advance-Decline Breadth
    if has_breadth and cfg.require_breadth:
        adv = float(row["adv"])
        dec = float(row["dec"])
        ad_ratio = adv / max(dec, 1.0)
        bull_req = cfg.expiry_ad_bull_min_ratio if is_expiry else cfg.ad_bull_min_ratio
        bear_req = cfg.expiry_ad_bear_max_ratio if is_expiry else cfg.ad_bear_max_ratio
        breadth_call_ok = (adv > dec) and (ad_ratio >= bull_req)
        breadth_put_ok = (dec > adv) and (ad_ratio <= bear_req)
    elif not cfg.require_breadth:
        breadth_call_ok = breadth_put_ok = True
    else:
        return False, False

    # D. Call vs Put Premium Imbalance
    min_gain = cfg.expiry_prem_min_gain_pct if is_expiry else cfg.prem_min_gain_pct
    min_spread = cfg.expiry_prem_min_spread_pct if is_expiry else cfg.prem_min_spread_pct
    prem_spread = call_chg_pct - put_chg_pct
    prem_call_ok = (
        call_chg_pct >= min_gain
        and put_chg_pct <= cfg.prem_opposite_max_pct
        and prem_spread >= min_spread
    )
    prem_put_ok = (
        put_chg_pct >= min_gain
        and call_chg_pct <= cfg.prem_opposite_max_pct
        and (-prem_spread) >= min_spread
    )

    call_valid = bool(pcr_call_ok and vwap_call_ok and breadth_call_ok and prem_call_ok and body_call_ok)
    put_valid = bool(pcr_put_ok and vwap_put_ok and breadth_put_ok and prem_put_ok and body_put_ok)
    return call_valid, put_valid


def run_option_buying_backtest(
    bars_df: pd.DataFrame,
    config: Optional[OptionBuyingConfig] = None,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
) -> Dict[str, Any]:
    """Run the deterministic v1.1.0 intraday option-buying backtest."""
    cfg = config or OptionBuyingConfig()
    df = bars_df.copy()
    ts_col = "date" if "date" in df.columns else ("timestamps" if "timestamps" in df.columns else df.columns[0])
    df["dt"] = pd.to_datetime(df[ts_col])
    if df["dt"].dt.tz is not None:
        df["dt"] = df["dt"].dt.tz_localize(None)
    df = df.sort_values("dt").reset_index(drop=True)
    if df.empty:
        return {"trades": [], "metrics": _compute_metrics([]), "monthly": _build_monthly_breakdown([])}

    if "vix" not in df.columns:
        df["vix"] = cfg.fallback_iv * 100.0
    df["trade_date"] = df["dt"].dt.date

    # Causal TR & ATR
    prev_close = df["close"].astype(float).shift(1)
    df["tr"] = pd.concat(
        [
            df["high"].astype(float) - df["low"].astype(float),
            (df["high"].astype(float) - prev_close).abs(),
            (df["low"].astype(float) - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr_n"] = df["tr"].rolling(cfg.atr_period, min_periods=cfg.atr_period).mean()
    df["atr_base"] = df["atr_n"].rolling(cfg.atr_baseline_bars, min_periods=cfg.atr_baseline_bars).mean()

    # Daily rolling IV percentile (prior 60 trading days' daily mean VIX)
    daily_vix = df.groupby("trade_date")["vix"].mean()
    daily_pctile: Dict[date, float] = {}
    vix_hist: List[float] = []
    for d_val, v_mean in daily_vix.items():
        if len(vix_hist) >= 10:
            window = vix_hist[-cfg.iv_lookback_days :]
            pct = 100.0 * sum(1 for x in window if x <= v_mean) / len(window)
            daily_pctile[d_val] = pct
        else:
            daily_pctile[d_val] = 50.0
        vix_hist.append(float(v_mean))

    has_pcr = "pcr" in df.columns
    has_breadth = "adv" in df.columns and "dec" in df.columns
    trades: List[Dict[str, Any]] = []

    for t_date, day_df in df.groupby("trade_date", sort=True):
        if start_date and t_date < start_date:
            continue
        if end_date and t_date > end_date:
            continue

        day_df = day_df.sort_values("dt").copy()
        day_df["vwap"] = _compute_session_vwap(day_df)
        target_expiry = resolve_nifty_weekly_expiry(t_date, skip_0_1_dte=False)
        is_expiry = target_expiry == t_date

        warmup_min = cfg.expiry_warmup_minutes if is_expiry else cfg.normal_warmup_minutes
        warmup_end = (datetime.combine(t_date, cfg.session_open) + timedelta(minutes=warmup_min)).time()
        entry_cutoff = cfg.expiry_entry_cutoff if is_expiry else cfg.normal_entry_cutoff
        eod_exit = cfg.expiry_eod_exit if is_expiry else cfg.normal_eod_exit
        max_trades = cfg.expiry_max_trades if is_expiry else cfg.normal_max_trades
        sl_pct = cfg.expiry_opt_sl_pct if is_expiry else cfg.opt_sl_pct
        tgt_pct = cfg.expiry_opt_tgt_pct if is_expiry else cfg.opt_tgt_pct
        hold_cap = cfg.expiry_max_hold_bars if is_expiry else cfg.max_hold_bars
        daily_cap = cfg.expiry_max_daily_loss_inr if is_expiry else cfg.max_daily_loss_inr

        first_row = day_df.iloc[0]
        iv_sess_open = max(float(first_row["vix"]), 1e-6)
        iv_pctile = daily_pctile.get(t_date, 50.0)

        # Benchmark ATM strike at session open for Call vs Put premium imbalance
        bench_strike = _atm_strike(float(first_row["open"]))
        open_dt = first_row["dt"].to_pydatetime() + timedelta(minutes=5)
        dte_open = compute_fractional_dte(target_expiry, open_dt)
        ref_call = max(black_76_price(float(first_row["open"]), bench_strike, dte_open, iv_sess_open / 100.0, cfg.r, "CE"), 0.5)
        ref_put = max(black_76_price(float(first_row["open"]), bench_strike, dte_open, iv_sess_open / 100.0, cfg.r, "PE"), 0.5)

        state = "S0_FLAT_IDLE"
        armed_count = 0
        trades_today = 0
        realized_pnl_today = 0.0
        daily_stopped = False
        session_locked = False

        pos_strike = 0.0
        pos_opt_type = ""
        pos_entry_dt: Optional[datetime] = None
        pos_entry_spot = 0.0
        pos_entry_prem = 0.0
        pos_peak_prem = 0.0
        pos_bars_held = 0
        pos_qty = 0

        prev_row: Optional[pd.Series] = None
        for _, row in day_df.iterrows():
            bar_close_dt = row["dt"].to_pydatetime() + timedelta(minutes=5)
            bar_close_t = bar_close_dt.time()
            close_px = float(row["close"])
            bar_iv_pct = float(row["vix"])
            bar_iv = bar_iv_pct / 100.0
            iv_delta_pct = (bar_iv_pct - iv_sess_open) / iv_sess_open * 100.0
            dte_now = compute_fractional_dte(target_expiry, bar_close_dt)

            if session_locked:
                prev_row = row
                continue

            # Current position mark-to-market
            cur_opt_prem = 0.0
            unrealized_pnl = 0.0
            if state in ("S3_IN_LONG_CALL", "S4_IN_LONG_PUT"):
                pos_bars_held += 1
                cur_opt_prem = black_76_price(close_px, pos_strike, dte_now, bar_iv, cfg.r, pos_opt_type)
                pos_peak_prem = max(pos_peak_prem, cur_opt_prem)
                unrealized_pnl = (cur_opt_prem - pos_entry_prem) * pos_qty

            # Priority 1 & 2: EOD_EXIT or DAILY_LOSS_CAP
            forced_reason = ""
            if bar_close_t >= eod_exit:
                forced_reason = "EOD_EXIT"
                session_locked = True
            elif (realized_pnl_today + unrealized_pnl) <= -daily_cap:
                forced_reason = "DAILY_LOSS_CAP"
                daily_stopped = True

            if forced_reason:
                if state in ("S3_IN_LONG_CALL", "S4_IN_LONG_PUT") and pos_entry_dt is not None:
                    costs = _calculate_option_buy_costs(pos_entry_prem, cur_opt_prem, pos_qty, cfg.slippage_per_share)
                    trades.append(
                        {
                            "date": str(t_date),
                            "is_expiry": is_expiry,
                            "opt_type": pos_opt_type,
                            "strike": pos_strike,
                            "entry_time": pos_entry_dt.strftime("%H:%M"),
                            "exit_time": bar_close_dt.strftime("%H:%M"),
                            "entry_spot": round(pos_entry_spot, 2),
                            "exit_spot": round(close_px, 2),
                            "entry_price": round(pos_entry_prem, 2),
                            "exit_price": round(cur_opt_prem, 2),
                            "qty": pos_qty,
                            "bars_held": pos_bars_held,
                            "exit_reason": forced_reason,
                            "gross_pnl": costs["gross_pnl"],
                            "total_costs": costs["total_costs"],
                            "net_pnl": costs["net_pnl"],
                        }
                    )
                    realized_pnl_today += costs["net_pnl"]
                    trades_today += 1
                state = "S0_FLAT_IDLE"
                armed_count = 0
                prev_row = row
                continue

            # Priority 3 & 4: In-position exits
            if state in ("S3_IN_LONG_CALL", "S4_IN_LONG_PUT"):
                vwap = float(row["vwap"])
                invalid_vwap = (
                    close_px < vwap * (1.0 - cfg.invalid_vwap_buffer_pct / 100.0)
                    if state == "S3_IN_LONG_CALL"
                    else close_px > vwap * (1.0 + cfg.invalid_vwap_buffer_pct / 100.0)
                )
                pcr_invalid = False
                if has_pcr and cfg.require_pcr:
                    pcr_val = float(row["pcr"])
                    pcr_invalid = (pcr_val < 1.00) if state == "S3_IN_LONG_CALL" else (pcr_val > 1.00)

                exit_reason = ""
                if cur_opt_prem <= pos_entry_prem * (1.0 - sl_pct / 100.0):
                    exit_reason = "SL_HIT"
                elif invalid_vwap:
                    exit_reason = "VWAP_BREAK"
                elif pcr_invalid:
                    exit_reason = "PCR_INVALID"
                elif iv_delta_pct <= cfg.iv_crush_exit_pct:
                    exit_reason = "IV_CRUSH"
                elif cur_opt_prem >= pos_entry_prem * (1.0 + tgt_pct / 100.0):
                    exit_reason = "TGT_HIT"
                elif (
                    pos_peak_prem >= pos_entry_prem * (1.0 + cfg.trail_activate_pct / 100.0)
                    and cur_opt_prem <= pos_peak_prem * (1.0 - cfg.trail_pct / 100.0)
                ):
                    exit_reason = "TRAIL_STOP"
                elif pos_bars_held >= hold_cap:
                    exit_reason = "TIME_STOP"

                if exit_reason and pos_entry_dt is not None:
                    costs = _calculate_option_buy_costs(pos_entry_prem, cur_opt_prem, pos_qty, cfg.slippage_per_share)
                    trades.append(
                        {
                            "date": str(t_date),
                            "is_expiry": is_expiry,
                            "opt_type": pos_opt_type,
                            "strike": pos_strike,
                            "entry_time": pos_entry_dt.strftime("%H:%M"),
                            "exit_time": bar_close_dt.strftime("%H:%M"),
                            "entry_spot": round(pos_entry_spot, 2),
                            "exit_spot": round(close_px, 2),
                            "entry_price": round(pos_entry_prem, 2),
                            "exit_price": round(cur_opt_prem, 2),
                            "qty": pos_qty,
                            "bars_held": pos_bars_held,
                            "exit_reason": exit_reason,
                            "gross_pnl": costs["gross_pnl"],
                            "total_costs": costs["total_costs"],
                            "net_pnl": costs["net_pnl"],
                        }
                    )
                    realized_pnl_today += costs["net_pnl"]
                    trades_today += 1
                    state = "S0_FLAT_IDLE"
                    armed_count = 0
                prev_row = row
                continue

            # Benchmark Call/Put premium changes
            call_prem_now = black_76_price(close_px, bench_strike, dte_now, bar_iv, cfg.r, "CE")
            put_prem_now = black_76_price(close_px, bench_strike, dte_now, bar_iv, cfg.r, "PE")
            call_chg_pct = (call_prem_now - ref_call) / ref_call * 100.0
            put_chg_pct = (put_prem_now - ref_put) / ref_put * 100.0

            call_valid, put_valid = _eval_setup(
                row=row,
                prev_row=prev_row,
                call_chg_pct=call_chg_pct,
                put_chg_pct=put_chg_pct,
                iv_pctile=iv_pctile,
                iv_delta_pct=iv_delta_pct,
                is_expiry=is_expiry,
                has_pcr=has_pcr,
                has_breadth=has_breadth,
                cfg=cfg,
            )

            session_active = (
                bar_close_t >= warmup_end
                and bar_close_t < entry_cutoff
                and trades_today < max_trades
                and not daily_stopped
            )

            if state == "S0_FLAT_IDLE":
                if session_active and call_valid:
                    state = "S1_ARMED_CALL"
                    armed_count = 1
                elif session_active and put_valid:
                    state = "S2_ARMED_PUT"
                    armed_count = 1
            elif state == "S1_ARMED_CALL":
                if call_valid and bar_close_t < entry_cutoff:
                    armed_count += 1
                else:
                    state = "S0_FLAT_IDLE"
                    armed_count = 0
            elif state == "S2_ARMED_PUT":
                if put_valid and bar_close_t < entry_cutoff:
                    armed_count += 1
                else:
                    state = "S0_FLAT_IDLE"
                    armed_count = 0

            # Enter on confirmation (supports confirm_bars == 1 immediately)
            if state in ("S1_ARMED_CALL", "S2_ARMED_PUT") and armed_count >= cfg.confirm_bars:
                pos_opt_type = "CE" if state == "S1_ARMED_CALL" else "PE"
                pos_strike = _atm_strike(close_px)
                pos_entry_prem = max(black_76_price(close_px, pos_strike, dte_now, bar_iv, cfg.r, pos_opt_type), 1.0)
                risk_per_lot = max(pos_entry_prem * (sl_pct / 100.0) * cfg.lot_size, 1.0)
                lots = max(1, min(cfg.max_lots, int(cfg.risk_budget_per_trade_inr // risk_per_lot)))
                pos_qty = lots * cfg.lot_size
                pos_entry_dt = bar_close_dt
                pos_entry_spot = close_px
                pos_peak_prem = pos_entry_prem
                pos_bars_held = 0
                state = "S3_IN_LONG_CALL" if pos_opt_type == "CE" else "S4_IN_LONG_PUT"
                armed_count = 0

            prev_row = row

    return {
        "trades": trades,
        "metrics": _compute_metrics(trades),
        "monthly": _build_monthly_breakdown(trades),
    }


def main(args: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Backtest Intraday Option-Buying Strategy (v1.1.0)")
    parser.add_argument("--data", type=Path, default=Path("data/nifty_vix_5m.parquet"))
    parser.add_argument("--months", type=int, default=12)
    parser.add_argument("--require-pcr", action="store_true", help="Require PCR column (off when absent)")
    parser.add_argument("--require-breadth", action="store_true", help="Require adv/dec columns (off when absent)")
    parser.add_argument("--out-csv", type=Path, default=Path("data/option_buying_v1_1y_trades.csv"))
    parsed = parser.parse_args(args)

    df = pd.read_parquet(parsed.data)
    ts_col = "date" if "date" in df.columns else df.columns[0]
    dts = pd.to_datetime(df[ts_col])
    max_date = dts.dt.date.max()
    start_date = (pd.Timestamp(max_date) - pd.DateOffset(months=parsed.months) + pd.Timedelta(days=1)).date()

    cfg = OptionBuyingConfig(require_pcr=parsed.require_pcr, require_breadth=parsed.require_breadth)
    res = run_option_buying_backtest(df, config=cfg, start_date=start_date, end_date=max_date)

    print(f"\n=== Option Buying v1.1.0 Backtest ({start_date} to {max_date}) ===")
    print(tabulate([res["metrics"]], headers="keys", tablefmt="github", floatfmt=".2f"))
    print("\n=== Month-by-Month PnL ===")
    print(tabulate(res["monthly"], headers="keys", tablefmt="github", showindex=False, floatfmt=".2f"))

    if res["trades"]:
        parsed.out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(res["trades"]).to_csv(parsed.out_csv, index=False)
        logger.info("Saved %d trades to %s", len(res["trades"]), parsed.out_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
