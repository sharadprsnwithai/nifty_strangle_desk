"""1-year forward backtest for the 09:20-09:30 NIFTY OrbOptionSellerDesk.

Mirrors the exact live/paper rules in ``strategy/orb_option_seller_desk.py``:
- 09:20-09:30 IST opening range (requires both 09:20 and 09:25 5m bars)
- Completed-bar signal: close > range_high (BULL -> sell ATM PE) or
  close < range_low (BEAR -> sell ATM CE)
- Filters: TWAP + EMA(9/21) alignment, 5m ADX(14) >= min_adx, MTF RSI(5m/15m),
  and NSE event-day skip
- Spot stop-loss at range_low (PE) / range_high (CE) with single intraday reversal
- Daily max-loss cap (Rs) and mandatory 15:10 IST EOD square-off
- Black-76 option pricing using 5m India VIX + NSE statutory costs & slippage
"""
from __future__ import annotations

import argparse
import contextlib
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

from scripts.orb_parquet_data import (
    MARKET_OPEN_MINUTE,
    OrbParquetChain,
    is_ltp_parquet_schema,
    load_orb_data_from_parquet,
)
from strategy.costs import calculate_trade_costs
from strategy.holidays import is_trading_holiday
from strategy.indicators import compute_adx14, compute_mtf_rsi
from strategy.event_calendar import event_day_name
from strategy.options_model import black_76_price, compute_fractional_dte
from strategy.orb_option_seller_desk import (
    DEFAULT_LOT_SIZE,
    _LAST_THURSDAY_EXPIRY,
    is_zero_dte,
    update_and_check_dte0_trail,
    update_and_check_mtm_step_lock,
)
from strategy.specs import (
    DEFAULT_ORB_DTE0_TRAIL_ARM_DECAY_PCT,
    DEFAULT_ORB_DTE0_TRAIL_BOUNCE_PCT,
    DEFAULT_ORB_EXIT_TIME_STR,
    DEFAULT_ORB_MTM_STEP_LOCK_ENABLED,
    DEFAULT_ORB_MTM_STEP_LOCK_PER_LOT,
    DEFAULT_ORB_PROFIT_TARGET_RS,
)

if hasattr(sys.stdout, "reconfigure"):
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("backtest.orb_option_seller")


@dataclass(frozen=True)
class OrbSellerBacktestConfig:
    """Configuration matching ``scripts/run_orb_option_seller_desk.py`` / docker-compose."""

    lots: int = 10
    lot_size: int = DEFAULT_LOT_SIZE
    range_start_time: time = time(9, 20)
    range_end_time: time = time(9, 30)
    entry_cutoff_time: time = time(15, 0)
    exit_cutoff_time: time = time(15, 10)
    use_trend_filters: bool = True
    min_adx: float = 20.0
    use_rsi_filter: bool = True
    skip_event_days: bool = True
    skip_0_1_dte: bool = False
    max_loss_rs: float = 0.0
    profit_target_rs: float = DEFAULT_ORB_PROFIT_TARGET_RS
    slippage: float = 0.50
    iv: float = 0.13
    r: float = 0.065
    intrabar_stops: bool = True
    dte0_trail_arm_decay_pct: float = DEFAULT_ORB_DTE0_TRAIL_ARM_DECAY_PCT
    dte0_trail_bounce_pct: float = DEFAULT_ORB_DTE0_TRAIL_BOUNCE_PCT
    mtm_step_lock_enabled: bool = DEFAULT_ORB_MTM_STEP_LOCK_ENABLED
    mtm_step_lock_per_lot: Tuple[Tuple[float, float], ...] = DEFAULT_ORB_MTM_STEP_LOCK_PER_LOT


def _shift_for_holiday(d: date) -> date:
    """Shift a weekly expiry backward onto the preceding trading day when it hits an NSE holiday."""
    cur = d
    for _ in range(7):
        if not is_trading_holiday(cur)[0]:
            return cur
        cur -= timedelta(days=1)
    return cur


def resolve_nifty_weekly_expiry(trade_date: date, skip_0_1_dte: bool = False) -> date:
    """Mirror ``OrbOptionSellerDesk.resolve_expiry`` across historical NSE schedules & holidays."""
    expiry_weekday = 3 if trade_date <= _LAST_THURSDAY_EXPIRY else 1
    days_ahead = (expiry_weekday - trade_date.weekday()) % 7
    base_expiry = trade_date + timedelta(days=days_ahead)
    expiry = _shift_for_holiday(base_expiry)
    if expiry < trade_date:
        base_expiry = base_expiry + timedelta(days=7)
        expiry = _shift_for_holiday(base_expiry)
    if skip_0_1_dte and (expiry - trade_date).days <= 1:
        expiry = _shift_for_holiday(base_expiry + timedelta(days=7))
    return expiry


def _atm_strike(spot: float) -> float:
    """Mirror ``OrbOptionSellerDesk.resolve_option_contract`` ATM rounding."""
    return float(math.floor(spot / 50.0 + 0.5) * 50.0)


def _compute_metrics(trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not trades:
        return {
            "trades": 0,
            "days_traded": 0,
            "reversals": 0,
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
        "reversals": sum(1 for t in trades if t.get("is_reversal")),
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round((wins / len(trades)) * 100.0, 1),
        "gross_pnl": round(sum(gross_pnls), 2),
        "brokerage": round(sum(float(t.get("brokerage", 0.0)) for t in trades), 2),
        "stt": round(sum(float(t.get("stt", 0.0)) for t in trades), 2),
        "other_taxes": round(sum(float(t.get("other_taxes", 0.0)) for t in trades), 2),
        "slippage": round(sum(float(t.get("slippage", 0.0)) for t in trades), 2),
        "total_costs": round(sum(costs), 2),
        "net_pnl": round(sum(net_pnls), 2),
        "profit_factor": pf,
        "max_drawdown": round(max_dd, 2),
        "avg_net_per_trade": round(sum(net_pnls) / len(trades), 2),
    }


def build_monthly_breakdown(trades: List[Dict[str, Any]]) -> pd.DataFrame:
    """Aggregate trade-level results into a month-by-month PnL table."""
    if not trades:
        return pd.DataFrame(
            columns=[
                "month",
                "trades",
                "days",
                "reversals",
                "wins",
                "losses",
                "win_pct",
                "gross_pnl",
                "costs",
                "net_pnl",
                "cum_net_pnl",
            ]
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
        brok = float(grp["brokerage"].sum()) if "brokerage" in grp.columns else 0.0
        stt = float(grp["stt"].sum()) if "stt" in grp.columns else 0.0
        other = float(grp["other_taxes"].sum()) if "other_taxes" in grp.columns else 0.0
        slip = float(grp["slippage"].sum()) if "slippage" in grp.columns else 0.0
        costs = float(grp["total_costs"].sum())
        net = float(grp["net_pnl"].sum())
        cum_net += net
        rows.append(
            {
                "month": month,
                "trades": n,
                "days": int(grp["date"].nunique()),
                "reversals": int(grp["is_reversal"].sum()),
                "wins": wins,
                "losses": losses,
                "win_pct": round((wins / n) * 100.0, 1),
                "gross_pnl": round(gross, 2),
                "brokerage": round(brok, 2),
                "stt": round(stt, 2),
                "other_taxes": round(other, 2),
                "slippage": round(slip, 2),
                "costs": round(costs, 2),
                "net_pnl": round(net, 2),
                "cum_net_pnl": round(cum_net, 2),
            }
        )
    return pd.DataFrame(rows)


def _build_trade_record(
    trade_date: date,
    direction: str,
    opt_type: str,
    strike: float,
    expiry: date,
    entry_dt: datetime,
    exit_dt: datetime,
    entry_spot: float,
    exit_spot: float,
    entry_px: float,
    exit_px: float,
    qty: int,
    slippage: float,
    exit_reason: str,
    is_reversal: bool,
    range_high: float,
    range_low: float,
    adx14: float,
) -> Dict[str, Any]:
    costs = calculate_trade_costs(
        entry_price=max(0.0, entry_px),
        exit_price=max(0.0, exit_px),
        quantity=qty,
        slippage_per_share=slippage,
    )
    other_taxes = round(
        float(costs["exchange_turnover_fee"])
        + float(costs["sebi_fee"])
        + float(costs["stamp_duty"])
        + float(costs["gst"]),
        2,
    )
    return {
        "date": str(trade_date),
        "direction": direction,
        "opt_type": opt_type,
        "strike": strike,
        "expiry": str(expiry),
        "entry_time": entry_dt.strftime("%H:%M"),
        "exit_time": exit_dt.strftime("%H:%M"),
        "entry_spot": round(entry_spot, 2),
        "exit_spot": round(exit_spot, 2),
        "entry_price": round(entry_px, 2),
        "exit_price": round(exit_px, 2),
        "qty": qty,
        "is_reversal": is_reversal,
        "exit_reason": exit_reason,
        "range_high": round(range_high, 2),
        "range_low": round(range_low, 2),
        "adx14": round(adx14, 1),
        "gross_pnl": costs["gross_pnl"],
        "brokerage": costs["brokerage"],
        "stt": costs["stt"],
        "other_taxes": other_taxes,
        "slippage": costs["total_slippage"],
        "total_costs": costs["total_costs"],
        "net_pnl": costs["net_pnl"],
    }


def _check_signal_on_bar(
    row: pd.Series,
    range_high: float,
    range_low: float,
    cfg: OrbSellerBacktestConfig,
) -> Optional[Tuple[str, str]]:
    """Mirror ``OrbOptionSellerDesk.evaluate_signal`` for a completed 5m bar."""
    if cfg.min_adx > 0 and float(row["adx14"]) < cfg.min_adx:
        return None
    close_px = float(row["close"])
    twap = float(row["twap"])
    ema9 = float(row["ema9"])
    ema21 = float(row["ema21"])
    rsi5 = float(row["rsi5"])
    rsi15 = float(row["rsi15"])

    specs = (
        ("BULL", "PE", close_px > range_high, close_px > twap and ema9 > ema21, rsi5 > rsi15 and rsi5 > 50.0),
        ("BEAR", "CE", close_px < range_low, close_px < twap and ema9 < ema21, rsi5 < rsi15 and rsi5 < 50.0),
    )
    for direction, opt_type, orb_ok, trend_ok, rsi_ok in specs:
        if not orb_ok:
            continue
        if cfg.use_trend_filters and not trend_ok:
            continue
        if cfg.use_rsi_filter and not rsi_ok:
            continue
        return direction, opt_type
    return None


def _resolve_option_price(
    option_chain: Optional[OrbParquetChain],
    trade_date: date,
    opt_type: str,
    strike: float,
    min_of_day: int,
    min_bound: int,
    spot_px: float,
    expiry: date,
    at_dt: datetime,
    bar_iv: float,
    r: float,
) -> float:
    """Resolve option price from real 1m chain when available, else Black-76."""
    if option_chain is not None:
        real_px = option_chain.lookup_ltp(trade_date, opt_type, strike, min_of_day, min_bound=min_bound)
        if real_px is not None:
            return real_px
        logger.debug("Missing real option quote for %s %s %.0f at min=%d; falling back to Black-76", trade_date, opt_type, strike, min_of_day)
    dte = compute_fractional_dte(expiry, at_dt)
    return black_76_price(spot_px, strike, dte, bar_iv, r, opt_type)


def run_orb_option_seller_backtest(
    bars_df: pd.DataFrame,
    config: Optional[OrbSellerBacktestConfig] = None,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    option_chain: Optional[OrbParquetChain] = None,
    auto_lot_size: bool = False,
) -> Dict[str, Any]:
    """Run deterministic 5m backtest matching ``OrbOptionSellerDesk``."""
    cfg = config or OrbSellerBacktestConfig()
    df = compute_mtf_rsi(bars_df, now_dt=None)
    if df.empty:
        return {"trades": [], "metrics": _compute_metrics([]), "monthly": build_monthly_breakdown([])}

    df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()
    df["ema21"] = df["close"].ewm(span=21, adjust=False).mean()
    df["adx14"] = compute_adx14(df)
    df["tp"] = (df["high"] + df["low"] + df["close"]) / 3.0
    if "vix" not in df.columns:
        df["vix"] = cfg.iv * 100.0
    df["trade_date"] = df["dt"].dt.date

    trades: List[Dict[str, Any]] = []

    for t_date, day_df in df.groupby("trade_date", sort=True):
        if start_date and t_date < start_date:
            continue
        if end_date and t_date > end_date:
            continue
        if cfg.skip_event_days and event_day_name(t_date):
            continue

        day_df = day_df.sort_values("dt").copy()
        day_df["twap"] = day_df["tp"].expanding().mean()

        times = day_df["dt"].dt.time
        range_bars = day_df[(times >= cfg.range_start_time) & (times < cfg.range_end_time)]
        if len(range_bars) != 2:
            continue
        range_high = float(range_bars["high"].max())
        range_low = float(range_bars["low"].min())
        target_expiry = (
            option_chain.expiry_by_day.get(t_date, resolve_nifty_weekly_expiry(t_date, skip_0_1_dte=cfg.skip_0_1_dte))
            if option_chain is not None
            else resolve_nifty_weekly_expiry(t_date, skip_0_1_dte=cfg.skip_0_1_dte)
        )
        day_lot_size = (
            option_chain.lot_size_by_day.get(t_date, cfg.lot_size)
            if (option_chain is not None and auto_lot_size)
            else cfg.lot_size
        )
        qty = cfg.lots * day_lot_size

        post_range = day_df[day_df["dt"].dt.time >= cfg.range_end_time]
        if post_range.empty:
            continue

        trades_today = 0
        realized_pnl_today = 0.0
        in_trade = False
        direction = ""
        opt_type = ""
        strike = 0.0
        entry_dt: Optional[datetime] = None
        entry_spot = 0.0
        entry_px = 0.0
        entry_adx = 0.0
        is_reversal = False
        day_closed = False
        trough_px = 0.0
        trail_armed = False
        peak_mtm: Optional[float] = None
        profit_lock_floor: Optional[float] = None
        profit_step_armed = False
        is_dte0 = is_zero_dte(target_expiry, t_date)

        for _, row in post_range.iterrows():
            if day_closed:
                break

            bar_dt = row["dt"].to_pydatetime()
            bar_close_dt = bar_dt + timedelta(minutes=5)
            bar_close_t = bar_close_dt.time()
            m_start = bar_dt.hour * 60 + bar_dt.minute - MARKET_OPEN_MINUTE
            m_close = m_start + 4
            close_px = float(row["close"])
            high_px = float(row["high"])
            low_px = float(row["low"])
            bar_iv = float(row["vix"]) / 100.0

            if not in_trade:
                if bar_close_t >= cfg.entry_cutoff_time or bar_close_t >= cfg.exit_cutoff_time:
                    break
                sig = _check_signal_on_bar(row, range_high, range_low, cfg)
                if sig is None:
                    continue
                direction, opt_type = sig
                strike = _atm_strike(close_px)
                entry_px = _resolve_option_price(
                    option_chain, t_date, opt_type, strike, m_close, m_start,
                    close_px, target_expiry, bar_close_dt, bar_iv, cfg.r,
                )
                entry_dt = bar_close_dt
                entry_spot = close_px
                entry_adx = float(row["adx14"])
                is_reversal = False
                in_trade = True
                trades_today = 1
                trough_px = entry_px
                trail_armed = False
                peak_mtm = realized_pnl_today
                profit_lock_floor = None
                profit_step_armed = False
                continue

            # Manage open position (mirrors OrbOptionSellerDesk.step)
            dte_close = compute_fractional_dte(target_expiry, bar_close_dt)
            cur_ltp = _resolve_option_price(
                option_chain, t_date, opt_type, strike, m_close, m_start,
                close_px, target_expiry, bar_close_dt, bar_iv, cfg.r,
            )
            fav_spot = low_px if opt_type == "CE" else high_px
            real_bar_min = (
                option_chain.min_ltp_in_range(t_date, opt_type, strike, m_start, m_close)
                if option_chain is not None
                else None
            )
            bar_best_opt = real_bar_min if real_bar_min is not None else black_76_price(fav_spot, strike, dte_close, bar_iv, cfg.r, opt_type)
            trough_px, trail_armed, trail_triggered = update_and_check_dte0_trail(
                entry_price=entry_px,
                cur_ltp=cur_ltp,
                trough_premium=trough_px,
                trail_armed=trail_armed,
                is_dte0=is_dte0,
                arm_decay_pct=cfg.dte0_trail_arm_decay_pct,
                bounce_pct=cfg.dte0_trail_bounce_pct,
                trough_candidate=bar_best_opt,
            )

            best_total_mtm_bar = realized_pnl_today + (entry_px - bar_best_opt) * qty
            total_pnl_close = realized_pnl_today + (entry_px - cur_ltp) * qty
            peak_mtm, profit_lock_floor, profit_step_armed, step_lock_triggered = update_and_check_mtm_step_lock(
                total_pnl=total_pnl_close,
                peak_mtm=peak_mtm,
                lock_floor=profit_lock_floor,
                step_armed=profit_step_armed,
                lots=cfg.lots,
                steps_per_lot=cfg.mtm_step_lock_per_lot,
                enabled=cfg.mtm_step_lock_enabled,
                peak_candidate=best_total_mtm_bar,
            )

            exit_reason = ""
            exit_spot = close_px
            exit_px = cur_ltp
            exit_min_idx = m_close

            if bar_close_t >= cfg.exit_cutoff_time:
                exit_reason = "EOD_CUTOFF"
            else:
                if cfg.max_loss_rs > 0 and total_pnl_close <= -abs(cfg.max_loss_rs):
                    exit_reason = "MAX_LOSS_CAP"
                elif cfg.profit_target_rs > 0 and total_pnl_close >= cfg.profit_target_rs:
                    exit_reason = "PROFIT_TARGET"
                elif step_lock_triggered:
                    exit_reason = "PROFIT_STEP_LOCK"
                else:
                    spot_stop_hit = False
                    if opt_type == "PE" and (low_px <= range_low if cfg.intrabar_stops else close_px <= range_low):
                        spot_stop_hit = True
                        exit_reason = "SPOT_STOP_RL"
                        exit_spot = range_low if cfg.intrabar_stops else close_px
                    elif opt_type == "CE" and (high_px >= range_high if cfg.intrabar_stops else close_px >= range_high):
                        spot_stop_hit = True
                        exit_reason = "SPOT_STOP_RH"
                        exit_spot = range_high if cfg.intrabar_stops else close_px

                    if spot_stop_hit:
                        if option_chain is not None and cfg.intrabar_stops:
                            breach_m = option_chain.find_spot_breach_minute(
                                t_date, opt_type, m_start, m_close, range_high, range_low
                            )
                            if breach_m is not None:
                                exit_min_idx = breach_m
                        exit_px = _resolve_option_price(
                            option_chain, t_date, opt_type, strike, exit_min_idx, m_start,
                            exit_spot, target_expiry, bar_close_dt, bar_iv, cfg.r,
                        )
                        if cfg.max_loss_rs > 0 and (realized_pnl_today + (entry_px - exit_px) * qty) <= -abs(cfg.max_loss_rs):
                            exit_reason = "MAX_LOSS_CAP"
                    elif trail_triggered:
                        exit_reason = "TRAIL_TROUGH_PCT"

            if not exit_reason:
                continue

            assert entry_dt is not None
            rec = _build_trade_record(
                trade_date=t_date,
                direction=direction,
                opt_type=opt_type,
                strike=strike,
                expiry=target_expiry,
                entry_dt=entry_dt,
                exit_dt=bar_close_dt,
                entry_spot=entry_spot,
                exit_spot=exit_spot,
                entry_px=entry_px,
                exit_px=exit_px,
                qty=qty,
                slippage=cfg.slippage,
                exit_reason=exit_reason,
                is_reversal=is_reversal,
                range_high=range_high,
                range_low=range_low,
                adx14=entry_adx,
            )
            trades.append(rec)
            realized_pnl_today += (entry_px - exit_px) * qty
            in_trade = False

            can_reverse = (
                exit_reason in ("SPOT_STOP_RL", "SPOT_STOP_RH")
                and trades_today == 1
                and bar_close_t < cfg.entry_cutoff_time
                and bar_close_t < cfg.exit_cutoff_time
                and (cfg.max_loss_rs <= 0.0 or realized_pnl_today > -abs(max(0.0, cfg.max_loss_rs)))
                and (cfg.profit_target_rs <= 0.0 or realized_pnl_today < cfg.profit_target_rs)
                and not profit_step_armed
            )
            if can_reverse:
                opt_type = "CE" if opt_type == "PE" else "PE"
                direction = "BEAR" if opt_type == "CE" else "BULL"
                strike = _atm_strike(exit_spot)
                entry_px = _resolve_option_price(
                    option_chain, t_date, opt_type, strike, exit_min_idx, m_start,
                    exit_spot, target_expiry, bar_close_dt, bar_iv, cfg.r,
                )
                entry_dt = bar_close_dt
                entry_spot = exit_spot
                entry_adx = float(row["adx14"])
                is_reversal = True
                in_trade = True
                trades_today = 2
                trough_px = entry_px
                trail_armed = False
                peak_mtm = realized_pnl_today
                profit_lock_floor = None
                profit_step_armed = False
            else:
                day_closed = True

    return {
        "trades": trades,
        "metrics": _compute_metrics(trades),
        "monthly": build_monthly_breakdown(trades),
    }


def main(args: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Backtest OrbOptionSellerDesk (09:20-09:30 ORB + Single Reversal)")
    parser.add_argument("--data", type=Path, default=Path("data/nifty_vix_5m.parquet"))
    parser.add_argument("--months", type=int, default=None, help="Trailing months to evaluate (default: 12 for 5m spot, all for LTP parquet)")
    parser.add_argument("--lots", type=int, default=10)
    parser.add_argument("--lot-size", type=int, default=DEFAULT_LOT_SIZE, help=f"Fixed NIFTY lot size (default: {DEFAULT_LOT_SIZE})")
    parser.add_argument("--auto-lot-size", action="store_true", help="Use actual per-expiry NSE lot size when available in data")
    parser.add_argument("--slippage", type=float, default=0.50, help="Slippage Rs/share per leg (default: 0.50)")
    parser.add_argument("--min-adx", type=float, default=20.0)
    parser.add_argument("--max-loss", type=float, default=0.0, help="Daily max loss cap in Rs (0 = disabled, matches live)")
    parser.add_argument(
        "--profit-target",
        type=float,
        default=DEFAULT_ORB_PROFIT_TARGET_RS,
        help=f"Optional hard daily profit target in Rs (0 = disabled, default: {int(DEFAULT_ORB_PROFIT_TARGET_RS)}, matches live)",
    )
    parser.add_argument(
        "--mtm-step-lock",
        dest="mtm_step_lock",
        action="store_true",
        default=DEFAULT_ORB_MTM_STEP_LOCK_ENABLED,
        help="Enable per-lot scaled MTM Step-Lock profit trailing (default: enabled, matches live)",
    )
    parser.add_argument(
        "--no-mtm-step-lock",
        dest="mtm_step_lock",
        action="store_false",
        help="Disable MTM Step-Lock profit trailing",
    )
    parser.add_argument(
        "--exit-time",
        type=str,
        default=DEFAULT_ORB_EXIT_TIME_STR,
        help=f"Mandatory EOD square-off IST HH:MM (default: {DEFAULT_ORB_EXIT_TIME_STR})",
    )
    parser.add_argument("--skip-0-1-dte", action="store_true")
    parser.add_argument("--close-only-stops", action="store_true", help="Check spot SL on 5m bar close only")
    parser.add_argument(
        "--dte0-trail-arm-decay",
        type=float,
        default=DEFAULT_ORB_DTE0_TRAIL_ARM_DECAY_PCT,
        help=f"0-DTE trailing SL arm decay fraction (0 = disabled, default: {DEFAULT_ORB_DTE0_TRAIL_ARM_DECAY_PCT:.2f})",
    )
    parser.add_argument(
        "--dte0-trail-bounce",
        type=float,
        default=DEFAULT_ORB_DTE0_TRAIL_BOUNCE_PCT,
        help=f"0-DTE trailing SL bounce fraction above trough (0 = disabled, default: {DEFAULT_ORB_DTE0_TRAIL_BOUNCE_PCT:.2f})",
    )
    parser.add_argument("--no-dte0-trail", action="store_true", help="Disable the 0-DTE trough-bounce trailing stop")
    parser.add_argument("--out-csv", type=Path, default=Path("data/orb_option_seller_1y_trades.csv"))
    parsed = parser.parse_args(args)
    if parsed.max_loss < 0:
        parser.error("--max-loss must be >= 0")
    if parsed.profit_target < 0:
        parser.error("--profit-target must be >= 0")
    if parsed.no_dte0_trail:
        parsed.dte0_trail_arm_decay = 0.0
        parsed.dte0_trail_bounce = 0.0
    if parsed.dte0_trail_arm_decay < 0 or parsed.dte0_trail_arm_decay >= 1:
        parser.error("--dte0-trail-arm-decay must be in [0, 1)")
    if parsed.dte0_trail_bounce < 0:
        parser.error("--dte0-trail-bounce must be >= 0")
    try:
        exit_cutoff_time = time.fromisoformat(parsed.exit_time)
    except ValueError as exc:
        parser.error("exit-time must use HH:MM format")
        raise SystemExit(2) from exc

    use_ltp_parquet = is_ltp_parquet_schema(parsed.data)
    option_chain: Optional[OrbParquetChain] = None
    if use_ltp_parquet:
        df, option_chain = load_orb_data_from_parquet(parsed.data, skip_0_1_dte=parsed.skip_0_1_dte)
    else:
        df = pd.read_parquet(parsed.data)

    ts_col = "date" if "date" in df.columns else df.columns[0]
    dts = pd.to_datetime(df[ts_col])
    max_date = dts.dt.date.max()
    eff_months = parsed.months if parsed.months is not None else (0 if use_ltp_parquet else 12)
    if eff_months > 0:
        start_ts = pd.Timestamp(max_date) - pd.DateOffset(months=eff_months) + pd.Timedelta(days=1)
        start_date = start_ts.date()
    else:
        start_date = dts.dt.date.min()

    cfg = OrbSellerBacktestConfig(
        lots=parsed.lots,
        lot_size=parsed.lot_size,
        min_adx=parsed.min_adx,
        max_loss_rs=parsed.max_loss,
        profit_target_rs=parsed.profit_target,
        exit_cutoff_time=exit_cutoff_time,
        skip_0_1_dte=parsed.skip_0_1_dte,
        slippage=parsed.slippage,
        intrabar_stops=not parsed.close_only_stops,
        dte0_trail_arm_decay_pct=parsed.dte0_trail_arm_decay,
        dte0_trail_bounce_pct=parsed.dte0_trail_bounce,
        mtm_step_lock_enabled=parsed.mtm_step_lock,
    )
    res = run_orb_option_seller_backtest(
        df,
        config=cfg,
        start_date=start_date,
        end_date=max_date,
        option_chain=option_chain,
        auto_lot_size=parsed.auto_lot_size,
    )

    print(f"\n=== OrbOptionSellerDesk Backtest ({parsed.data.name}: {start_date} to {max_date}) ===")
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
