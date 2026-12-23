"""Mirrored Bear Call Seller (Naked & Credit Spread) Backtester vs HB Put Seller."""
from __future__ import annotations

import argparse
import calendar
import json
import math
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from strategy.costs import calculate_long_option_costs, calculate_trade_costs
from strategy.event_calendar import event_day_name
from strategy.holidays import is_nse_holiday
from strategy.indicators import compute_rsi14
from strategy.options_model import black_76_price

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError, ValueError):
        pass


@dataclass(frozen=True)
class HbOptionSellerSimConfig:
    """Unified simulation config supporting both Bear Call ('CE') and Bull Put ('PE')."""

    label: str
    side: str = "CE"  # "CE" or "PE"
    otm_pct: float = 0.05
    hedge_wing_otm_pct: float = 0.0  # > 0 creates credit spread (e.g. 0.10 -> 10% OTM long wing)
    max_positions: int = 12
    lots_per_stock: int = 1
    min_entry_dte: int = 7
    exit_dte: int = 2
    tp_credit_pct: float = 0.55
    trail_lock_trigger_pct: float = 0.40
    trail_lock_floor_pct: float = 0.15
    rsi_period: int = 14
    rsi_threshold: float = 50.0
    ema_band_period: int = 20
    ema_trend_period: int = 200
    daily_rsi_period: int = 14
    oversold_rsi_block: float = 0.0  # For CE: block new entry if daily stock RSI < this
    nifty_oversold_rsi_block: float = 0.0  # For CE: block new entry if daily NIFTY RSI < this
    min_credit_rs: float = 1500.0
    nifty_ema50_gate: bool = True
    vix_spike_block: bool = True
    vix_max_level: float = 24.0
    vix_spike_ratio: float = 1.15
    skip_event_days: bool = True
    max_total_margin_rs: float = 1_700_000.0
    nrml_margin_pct: float = 0.22
    vrp_mult: float = 1.00
    slippage_pct_of_prem: float = 0.015

    def __post_init__(self) -> None:
        if self.side not in ("CE", "PE"):
            raise ValueError(f"side must be 'CE' or 'PE', got {self.side!r}")
        if self.hedge_wing_otm_pct > 0 and self.hedge_wing_otm_pct <= self.otm_pct:
            raise ValueError("hedge_wing_otm_pct must exceed otm_pct when hedging spread")


def _norm_dates(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "date" in out.columns:
        dts = pd.DatetimeIndex(pd.to_datetime(out["date"]))
        out = out.drop(columns=["date"])
    elif "d" in out.columns:
        dts = pd.DatetimeIndex(pd.to_datetime(out["d"]))
    else:
        dts = pd.DatetimeIndex(pd.to_datetime(out.index))
    if dts.tz is not None:
        dts = dts.tz_convert("Asia/Kolkata").tz_localize(None)
    out = out.rename(columns={c: str(c).lower() for c in out.columns})
    out["d"] = dts.normalize().astype("datetime64[ns]")
    out["trade_d"] = out["d"].dt.date
    out = out.sort_values("d").drop_duplicates(subset=["trade_d"], keep="last").reset_index(drop=True)
    for col in ("open", "high", "low", "close"):
        if col in out.columns:
            out[col] = out[col].astype(float)
    return out


def load_stitched_hb_data(data_dir: Path) -> Tuple[Dict[str, pd.DataFrame], Dict[str, int], pd.DataFrame, pd.DataFrame]:
    """Load stitched 2023-11..2026-12 daily Kite bars for HB50 universe + NIFTY + VIX."""
    u_data = json.loads((data_dir / "hb_top50_fno_universe.json").read_text(encoding="utf-8"))
    stocks = u_data["stocks"]
    lot_by_sym = {str(s["symbol"]).upper(): int(s["lot_size"]) for s in stocks}
    target_syms = set(lot_by_sym.keys())

    # Equities: normalize per symbol/source before concat to keep tz clean across parquets
    per_sym_frames: Dict[str, List[pd.DataFrame]] = {}
    for prio, p in ((0, data_dir / "stock_swing_kite_daily.parquet"), (1, data_dir / "hb50_kite_daily.parquet")):
        if not p.exists():
            continue
        df_raw = pd.read_parquet(p)
        df_raw = df_raw[df_raw["symbol"].isin(target_syms)].copy()
        for sym, grp in df_raw.groupby("symbol"):
            g_norm = _norm_dates(grp.drop(columns=["symbol"]))
            g_norm["src_prio"] = prio
            per_sym_frames.setdefault(str(sym).upper(), []).append(g_norm)

    stock_dfs: Dict[str, pd.DataFrame] = {}
    for sym, sym_list in per_sym_frames.items():
        merged = pd.concat(sym_list, ignore_index=True)
        merged = merged.sort_values(["d", "src_prio"]).drop_duplicates(subset=["trade_d"], keep="last").reset_index(drop=True)
        stock_dfs[sym] = merged

    # NIFTY: stitch nifty_kite_daily (2023-11..2026-12-01) + tail from nifty_daily_10y or Yahoo ^NSEI
    nifty_frames: List[pd.DataFrame] = []
    nk_path = data_dir / "nifty_kite_daily.parquet"
    if nk_path.exists():
        nifty_frames.append(_norm_dates(pd.read_parquet(nk_path)))
    n10_path = data_dir / "nifty_daily_10y.parquet"
    if n10_path.exists():
        nifty_frames.append(_norm_dates(pd.read_parquet(n10_path)))
    nifty_all = pd.concat(nifty_frames, ignore_index=True) if nifty_frames else pd.DataFrame()
    nifty_df = (
        nifty_all.sort_values("d").drop_duplicates(subset=["trade_d"], keep="first").reset_index(drop=True)
        if not nifty_all.empty
        else pd.DataFrame()
    )
    max_stock_d = max((df["trade_d"].max() for df in stock_dfs.values() if not df.empty), default=date(2026, 12, 1))
    if nifty_df.empty or nifty_df["trade_d"].max() < max_stock_d:
        import yfinance as yf

        dl = yf.download("^NSEI", start="2026-11-25", end="2026-12-23", progress=False, auto_adjust=True)
        if not dl.empty:
            if isinstance(dl.columns, pd.MultiIndex):
                dl = dl.xs("^NSEI", axis=1, level=1)
            dl_clean = dl[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"]).reset_index()
            dl_clean.columns = ["date", "open", "high", "low", "close", "volume"]
            nifty_frames.append(_norm_dates(dl_clean))
            nifty_all = pd.concat(nifty_frames, ignore_index=True)
            nifty_df = nifty_all.sort_values("d").drop_duplicates(subset=["trade_d"], keep="first").reset_index(drop=True)

    # VIX: stitch india_vix_3y (2023-10..2026-11) + hb_indiavix_daily (2024-12..2026-12-17)
    vix_frames: List[pd.DataFrame] = []
    v3_path = data_dir / "india_vix_3y.parquet"
    if v3_path.exists():
        vix_frames.append(_norm_dates(pd.read_parquet(v3_path)))
    hv_path = data_dir / "hb_indiavix_daily.parquet"
    if hv_path.exists():
        vix_frames.append(_norm_dates(pd.read_parquet(hv_path)))
    vix_all = pd.concat(vix_frames, ignore_index=True)
    vix_df = vix_all.sort_values("d").drop_duplicates(subset=["trade_d"], keep="last").reset_index(drop=True)

    return stock_dfs, lot_by_sym, nifty_df, vix_df


def _last_tuesday_expiry(year: int, month: int) -> date:
    last_day = calendar.monthrange(year, month)[1]
    d = date(year, month, last_day)
    while d.weekday() != 1:
        d -= timedelta(days=1)
    while is_nse_holiday(d) or d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def _select_monthly_expiry(today: date, min_entry_dte: int) -> Tuple[date, int]:
    y, m = today.year, today.month
    for _ in range(4):
        exp = _last_tuesday_expiry(y, m)
        if exp >= today:
            dte = int(np.busday_count(today, exp))
            if dte >= min_entry_dte:
                return exp, dte
        m += 1
        if m > 12:
            m = 1
            y += 1
    raise RuntimeError(f"Could not find expiry >= {min_entry_dte} DTE from {today}")


def strike_step_for_spot(spot: float) -> float:
    return 50.0 if spot >= 2000 else (20.0 if spot >= 500 else (10.0 if spot >= 200 else 5.0))


def prepare_symbol_table(raw_df: pd.DataFrame, cfg: HbOptionSellerSimConfig) -> Dict[date, Dict[str, Any]]:
    """Compute zero-lookahead weekly RSI + daily EMA20 H/L + EMA200 + daily RSI signals."""
    df = _norm_dates(raw_df)
    if df.empty or len(df) < max(cfg.ema_trend_period, 60):
        return {}

    df["ema20_high"] = df["high"].ewm(span=cfg.ema_band_period, adjust=False).mean()
    df["ema20_low"] = df["low"].ewm(span=cfg.ema_band_period, adjust=False).mean()
    df["ema200"] = df["close"].ewm(span=cfg.ema_trend_period, adjust=False).mean()
    df["daily_rsi"] = compute_rsi14(df["close"], cfg.daily_rsi_period)

    log_ret = np.log(df["close"] / df["close"].shift(1))
    df["hv20"] = log_ret.rolling(20, min_periods=10).std() * math.sqrt(252.0)

    # Completed weekly bars shifted strictly past week end (zero look-ahead)
    w_df = (
        df.set_index("d")
        .resample("W-FRI")
        .agg(w_close=("close", "last"), last_d=("close", lambda s: s.index.max() if len(s) else pd.NaT))
        .dropna(subset=["w_close", "last_d"])
        .reset_index(drop=True)
    )
    w_df["w_rsi"] = compute_rsi14(w_df["w_close"], cfg.rsi_period)
    w_df["week_monday"] = w_df["last_d"].dt.to_period("W-SUN").apply(lambda p: p.start_time).astype("datetime64[ns]")
    w_df["available_from"] = (w_df["week_monday"] + pd.Timedelta(days=7)).astype("datetime64[ns]")

    merged = pd.merge_asof(
        df.sort_values("d"),
        w_df[["available_from", "w_rsi"]].sort_values("available_from"),
        left_on="d",
        right_on="available_from",
        direction="backward",
    )

    out: Dict[date, Dict[str, Any]] = {}
    is_call = cfg.side == "CE"
    for idx, row in enumerate(merged.itertuples(index=False)):
        if idx < max(cfg.ema_trend_period, 60) or pd.isna(row.w_rsi):
            continue
        spot = float(row.close)
        e20h = float(row.ema20_high)
        e20l = float(row.ema20_low)
        e200 = float(row.ema200)
        wrsi = float(row.w_rsi)
        drsi = float(row.daily_rsi)
        if is_call:
            trend_ok = (wrsi < cfg.rsi_threshold) and (spot < e20l) and (spot < e200)
            squeeze_ok = cfg.oversold_rsi_block <= 0.0 or drsi >= cfg.oversold_rsi_block
            entry_signal = trend_ok and squeeze_ok
            exit_signal = spot > e20h
            rank_score = (1.0 - spot / e200) if e200 > 0 else 0.0
        else:
            entry_signal = (wrsi > cfg.rsi_threshold) and (spot > e20h) and (spot > e200)
            exit_signal = spot < e20l
            rank_score = (spot / e200 - 1.0) if e200 > 0 else 0.0

        out[row.trade_d] = {
            "spot": spot,
            "hv20": float(row.hv20) if pd.notna(row.hv20) else 0.25,
            "daily_rsi": drsi,
            "entry_signal": entry_signal,
            "exit_signal": exit_signal,
            "rank_score": rank_score,
        }
    return out


def compute_spread_trade_pnl(
    short_entry: float,
    short_exit: float,
    qty: int,
    slippage_pct: float,
    wing_entry: float = 0.0,
    wing_exit: float = 0.0,
) -> Dict[str, float]:
    """Compute realistic 1-leg short or 2-leg credit spread net P&L and fees."""
    slip_s = max(0.05, 0.5 * (short_entry + short_exit) * slippage_pct)
    s_costs = calculate_trade_costs(short_entry, short_exit, qty, slippage_per_share=slip_s)
    if wing_entry <= 0.0 and wing_exit <= 0.0:
        return {
            "gross_pnl": s_costs["gross_pnl"],
            "total_costs": s_costs["total_costs"],
            "net_pnl": s_costs["net_pnl"],
        }
    slip_l = max(0.05, 0.5 * (wing_entry + wing_exit) * slippage_pct)
    l_costs = calculate_long_option_costs(wing_entry, wing_exit, qty, slippage_per_share=slip_l)
    return {
        "gross_pnl": round(s_costs["gross_pnl"] + l_costs["gross_pnl"], 2),
        "total_costs": round(s_costs["total_costs"] + l_costs["total_costs"], 2),
        "net_pnl": round(s_costs["net_pnl"] + l_costs["net_pnl"], 2),
    }


def run_hb_option_simulation(
    stock_dfs: Dict[str, pd.DataFrame],
    lot_by_sym: Dict[str, int],
    nifty_df: pd.DataFrame,
    vix_df: pd.DataFrame,
    cfg: HbOptionSellerSimConfig,
    start_date: date,
    end_date: date,
    initial_capital: float = 2_500_000.0,
) -> Dict[str, Any]:
    """Run causal daily 15:20 simulation for CE/PE short options or credit spreads."""
    sym_tables = {sym: prepare_symbol_table(df, cfg) for sym, df in stock_dfs.items()}

    ndf = _norm_dates(nifty_df)
    ndf["ema50"] = ndf["close"].ewm(span=50, adjust=False).mean()
    ndf["n_rsi"] = compute_rsi14(ndf["close"], 14)
    nifty_by_d = {r.trade_d: (float(r.close), float(r.ema50), float(r.n_rsi)) for r in ndf.itertuples(index=False)}
    trade_dates = [d for d in sorted(nifty_by_d.keys()) if start_date <= d <= end_date]

    vdf = _norm_dates(vix_df)
    vdf["ma5"] = vdf["close"].shift(1).rolling(5, min_periods=5).mean()
    vix_by_d = {r.trade_d: (float(r.close), float(r.ma5) if pd.notna(r.ma5) else float(r.close)) for r in vdf.itertuples(index=False)}

    realized_equity = initial_capital
    positions: Dict[str, Dict[str, Any]] = {}
    nav_rows: List[Dict[str, Any]] = []
    trades: List[Dict[str, Any]] = []
    regime_active_days = 0
    margin_blocked = 0
    is_call = cfg.side == "CE"
    is_spread = cfg.hedge_wing_otm_pct > 0.0

    for d_val in trade_dates:
        n_spot, n_ema50, n_rsi = nifty_by_d.get(d_val, (0.0, 0.0, 50.0))
        v_spot, v_ma5 = vix_by_d.get(d_val, (15.0, 15.0))

        # 1. Monitor open positions
        for sym in list(positions.keys()):
            pos = positions[sym]
            snap = sym_tables.get(sym, {}).get(d_val)
            if snap is None:
                continue
            spot = snap["spot"]
            dte_rem = max(0, int(np.busday_count(d_val, pos["expiry"])))
            iv_cur = max(0.14, snap["hv20"] * cfg.vrp_mult)
            short_px = black_76_price(spot, pos["strike"], max(float(dte_rem), 0.1), iv=iv_cur, opt_type=cfg.side)
            wing_px = (
                black_76_price(spot, pos["wing_strike"], max(float(dte_rem), 0.1), iv=iv_cur, opt_type=cfg.side)
                if is_spread
                else 0.0
            )
            pos["last_short_px"] = short_px
            pos["last_wing_px"] = wing_px

            cur_spread_val = max(0.0, short_px - wing_px) if is_spread else short_px
            cur_prof_pct = (pos["net_credit_px"] - cur_spread_val) / pos["net_credit_px"] if pos["net_credit_px"] > 0 else 0.0
            if cur_prof_pct > pos["max_profit_pct"]:
                pos["max_profit_pct"] = cur_prof_pct

            tp_target = pos["net_credit_px"] * (1.0 - cfg.tp_credit_pct)
            exit_reason: Optional[str] = None
            if cur_spread_val <= tp_target:
                exit_reason = f"TP_{int(round(cfg.tp_credit_pct * 100))}PCT"
            elif (
                cfg.trail_lock_trigger_pct > 0
                and pos["max_profit_pct"] >= cfg.trail_lock_trigger_pct
                and cur_prof_pct <= cfg.trail_lock_floor_pct
            ):
                exit_reason = "TRAIL_LOCK"
            elif dte_rem <= cfg.exit_dte:
                exit_reason = "PRE_EXPIRY"
            elif snap["exit_signal"]:
                exit_reason = "EMA20_HIGH" if is_call else "EMA20_LOW"

            if exit_reason is not None:
                pnl = compute_spread_trade_pnl(
                    short_entry=pos["short_entry_px"],
                    short_exit=short_px,
                    qty=pos["qty"],
                    slippage_pct=cfg.slippage_pct_of_prem,
                    wing_entry=pos["wing_entry_px"],
                    wing_exit=wing_px,
                )
                realized_equity += pnl["net_pnl"]
                trades.append(
                    {
                        "symbol": sym,
                        "side": cfg.side,
                        "entry_date": pos["entry_date"],
                        "exit_date": d_val,
                        "hold_days": (d_val - pos["entry_date"]).days,
                        "strike": pos["strike"],
                        "wing_strike": pos["wing_strike"],
                        "qty": pos["qty"],
                        "entry_credit_px": round(pos["net_credit_px"], 2),
                        "exit_debit_px": round(cur_spread_val, 2),
                        "gross_pnl": pnl["gross_pnl"],
                        "costs": pnl["total_costs"],
                        "net_pnl": pnl["net_pnl"],
                        "exit_reason": exit_reason,
                    }
                )
                positions.pop(sym, None)

        # 2. Check macro entry gates
        can_enter = True
        if cfg.skip_event_days and event_day_name(d_val) is not None:
            can_enter = False
        if can_enter and cfg.nifty_ema50_gate:
            if (is_call and n_spot >= n_ema50) or ((not is_call) and n_spot <= n_ema50):
                can_enter = False
        if can_enter and is_call and cfg.nifty_oversold_rsi_block > 0 and n_rsi < cfg.nifty_oversold_rsi_block:
            can_enter = False
        if can_enter and cfg.vix_spike_block:
            if v_spot > cfg.vix_max_level or (v_ma5 > 0 and v_spot > v_ma5 * cfg.vix_spike_ratio):
                can_enter = False

        if can_enter:
            regime_active_days += 1

        if can_enter and len(positions) < cfg.max_positions:
            cands: List[Tuple[float, str, Dict[str, Any]]] = []
            for sym, table in sym_tables.items():
                if sym in positions:
                    continue
                snap = table.get(d_val)
                if snap is not None and snap["entry_signal"] and not snap["exit_signal"]:
                    cands.append((snap["rank_score"], sym, snap))
            cands.sort(key=lambda x: x[0], reverse=True)

            cur_margin = sum(p["margin_rs"] for p in positions.values())
            for _, sym, snap in cands:
                if len(positions) >= cfg.max_positions:
                    break
                lot_size = lot_by_sym.get(sym, 0)
                if lot_size <= 0:
                    continue
                spot = snap["spot"]
                qty = lot_size * cfg.lots_per_stock
                expiry, dte_t = _select_monthly_expiry(d_val, cfg.min_entry_dte)
                step = strike_step_for_spot(spot)
                dir_sign = 1.0 if is_call else -1.0
                short_k = round((spot * (1.0 + dir_sign * cfg.otm_pct)) / step) * step
                wing_k = (
                    round((spot * (1.0 + dir_sign * cfg.hedge_wing_otm_pct)) / step) * step
                    if is_spread
                    else 0.0
                )
                if is_spread and ((is_call and wing_k <= short_k) or ((not is_call) and wing_k >= short_k)):
                    continue

                iv_entry = max(0.14, snap["hv20"] * cfg.vrp_mult)
                short_px = black_76_price(spot, short_k, float(dte_t), iv=iv_entry, opt_type=cfg.side)
                wing_px = black_76_price(spot, wing_k, float(dte_t), iv=iv_entry, opt_type=cfg.side) if is_spread else 0.0
                net_credit_px = short_px - wing_px
                if net_credit_px * qty < cfg.min_credit_rs:
                    continue

                naked_margin = max(short_k, spot) * qty * cfg.nrml_margin_pct
                if is_spread:
                    width_loss = max(0.0, abs(wing_k - short_k) - net_credit_px) * qty
                    est_margin = min(naked_margin, width_loss + 0.04 * spot * qty)
                else:
                    est_margin = naked_margin

                if cfg.max_total_margin_rs > 0 and (cur_margin + est_margin) > cfg.max_total_margin_rs:
                    margin_blocked += 1
                    continue

                cur_margin += est_margin
                positions[sym] = {
                    "symbol": sym,
                    "entry_date": d_val,
                    "expiry": expiry,
                    "strike": short_k,
                    "wing_strike": wing_k,
                    "qty": qty,
                    "short_entry_px": short_px,
                    "wing_entry_px": wing_px,
                    "net_credit_px": net_credit_px,
                    "last_short_px": short_px,
                    "last_wing_px": wing_px,
                    "max_profit_pct": 0.0,
                    "margin_rs": est_margin,
                }

        unrealized = sum(
            ((p["short_entry_px"] - p["last_short_px"]) - (p["wing_entry_px"] - p["last_wing_px"])) * p["qty"]
            for p in positions.values()
        )
        nav = realized_equity + unrealized
        margin_used = sum(p["margin_rs"] for p in positions.values())
        nav_rows.append(
            {"date": d_val, "nav": round(nav, 2), "open_pos": len(positions), "margin_used": round(margin_used, 0)}
        )

    nav_df = pd.DataFrame(nav_rows)
    tdf = pd.DataFrame(trades)
    n0 = float(nav_df["nav"].iloc[0]) if not nav_df.empty else initial_capital
    n1 = float(nav_df["nav"].iloc[-1]) if not nav_df.empty else initial_capital
    rets = nav_df["nav"].pct_change().dropna() if not nav_df.empty else pd.Series(dtype=float)
    sharpe = (float(rets.mean()) / float(rets.std()) * math.sqrt(252.0)) if len(rets) > 2 and float(rets.std()) > 0 else 0.0
    max_dd = (
        float(((nav_df["nav"].cummax() - nav_df["nav"]) / nav_df["nav"].cummax()).max() * 100.0)
        if not nav_df.empty
        else 0.0
    )
    wins = int((tdf["net_pnl"] > 0).sum()) if not tdf.empty else 0
    pos_s = float(tdf.loc[tdf["net_pnl"] > 0, "net_pnl"].sum()) if not tdf.empty else 0.0
    neg_s = float(abs(tdf.loc[tdf["net_pnl"] < 0, "net_pnl"].sum())) if not tdf.empty else 0.0
    pf = round(pos_s / neg_s, 2) if neg_s > 0 else (99.9 if pos_s > 0 else 0.0)

    return {
        "nav_df": nav_df,
        "trades_df": tdf,
        "summary": {
            "variant": cfg.label,
            "trades": len(tdf),
            "open": len(positions),
            "win%": round(wins / len(tdf) * 100.0, 1) if not tdf.empty else 0.0,
            "PF": pf,
            "ret%": round((n1 / n0 - 1.0) * 100.0, 2),
            "Sharpe": round(sharpe, 2),
            "MaxDD%": round(max_dd, 2),
            "net_PnL": round(n1 - n0, 0),
            "realized": round(realized_equity - initial_capital, 0),
            "max_margin_L": round(float(nav_df["margin_used"].max()) / 1e5, 2) if not nav_df.empty else 0.0,
            "active_d": regime_active_days,
            "margin_blk": margin_blocked,
        },
    }


def _evaluate_window(
    title: str,
    stock_dfs: Dict[str, pd.DataFrame],
    lot_by_sym: Dict[str, int],
    nifty_df: pd.DataFrame,
    vix_df: pd.DataFrame,
    start_d: date,
    end_d: date,
    capital: float,
) -> List[Dict[str, Any]]:
    configs = [
        HbOptionSellerSimConfig("CE_Naked_5OTM_Strict", side="CE", otm_pct=0.05, vix_max_level=20.0, vrp_mult=1.00),
        HbOptionSellerSimConfig(
            "CE_Naked_5OTM_SqzGuard",
            side="CE",
            otm_pct=0.05,
            vix_max_level=24.0,
            oversold_rsi_block=28.0,
            nifty_oversold_rsi_block=30.0,
            vrp_mult=1.00,
        ),
        HbOptionSellerSimConfig(
            "CE_Naked_4OTM_SqzGuard",
            side="CE",
            otm_pct=0.04,
            vix_max_level=24.0,
            oversold_rsi_block=28.0,
            nifty_oversold_rsi_block=30.0,
            vrp_mult=1.00,
        ),
        HbOptionSellerSimConfig(
            "CE_Spread_5_10_SqzGuard",
            side="CE",
            otm_pct=0.05,
            hedge_wing_otm_pct=0.10,
            min_credit_rs=750.0,
            vix_max_level=24.0,
            oversold_rsi_block=28.0,
            nifty_oversold_rsi_block=30.0,
            vrp_mult=1.00,
        ),
        HbOptionSellerSimConfig(
            "CE_Spread_4_9_SqzGuard",
            side="CE",
            otm_pct=0.04,
            hedge_wing_otm_pct=0.09,
            min_credit_rs=750.0,
            vix_max_level=24.0,
            oversold_rsi_block=28.0,
            nifty_oversold_rsi_block=30.0,
            vrp_mult=1.00,
        ),
        HbOptionSellerSimConfig(
            "CE_Spread_4_9_LowIV0.90",
            side="CE",
            otm_pct=0.04,
            hedge_wing_otm_pct=0.09,
            min_credit_rs=750.0,
            vix_max_level=24.0,
            oversold_rsi_block=28.0,
            nifty_oversold_rsi_block=30.0,
            vrp_mult=0.90,
        ),
        HbOptionSellerSimConfig(
            "PE_Bull_Baseline",
            side="PE",
            otm_pct=0.05,
            vix_max_level=20.0,
            vrp_mult=1.15,
        ),
    ]

    summaries: List[Dict[str, Any]] = []
    results_by_name: Dict[str, Dict[str, Any]] = {}
    for cfg in configs:
        res = run_hb_option_simulation(stock_dfs, lot_by_sym, nifty_df, vix_df, cfg, start_d, end_d, capital)
        summaries.append(res["summary"])
        results_by_name[cfg.label] = res

    # Mutual-exclusion combined NAV (PE above 50EMA + best CE spread/naked below 50EMA)
    pe_nav = results_by_name["PE_Bull_Baseline"]["nav_df"].set_index("date")["nav"]
    best_ce_name = max(
        (k for k in results_by_name if k.startswith("CE_")),
        key=lambda k: results_by_name[k]["summary"]["net_PnL"],
    )
    ce_nav = results_by_name[best_ce_name]["nav_df"].set_index("date")["nav"]
    comb_pnl = (pe_nav - capital) + (ce_nav - capital)
    comb_nav = capital + comb_pnl
    rets = comb_nav.pct_change().dropna()
    comb_dd = float(((comb_nav.cummax() - comb_nav) / comb_nav.cummax()).max() * 100.0) if not comb_nav.empty else 0.0
    comb_sh = (float(rets.mean()) / float(rets.std()) * math.sqrt(252.0)) if len(rets) > 2 and float(rets.std()) > 0 else 0.0

    print(f"\n=== {title} ({start_d} -> {end_d}, Capital Rs {capital:,.0f}) ===")
    print(pd.DataFrame(summaries).to_string(index=False))
    print(
        f"-> Combined (PE_Bull_Baseline + {best_ce_name}): "
        f"Net PnL Rs {float(comb_pnl.iloc[-1]):+,.0f} ({float(comb_pnl.iloc[-1]) / capital * 100.0:+.2f}%) | "
        f"MaxDD {comb_dd:.2f}% | Sharpe {comb_sh:.2f}"
    )

    best_tdf = results_by_name[best_ce_name]["trades_df"]
    if not best_tdf.empty:
        print(f"--- Exit Breakdown ({best_ce_name}) ---")
        print(
            best_tdf.groupby("exit_reason")
            .agg(
                trades=("net_pnl", "count"),
                win_pct=("net_pnl", lambda x: round(float((x > 0).mean()) * 100.0, 1)),
                net_pnl=("net_pnl", "sum"),
            )
            .round(1)
        )
    return summaries


def main() -> int:
    parser = argparse.ArgumentParser(description="Backtest Bear Call Seller (Naked & Spread) vs HB Put Seller")
    parser.add_argument("--capital", type=float, default=2_000_000.0)
    args = parser.parse_args()

    data_dir = ROOT_DIR / "data"
    stock_dfs, lot_by_sym, nifty_df, vix_df = load_stitched_hb_data(data_dir)
    print(
        f"Loaded {len(stock_dfs)} HB50 symbols | NIFTY: {nifty_df['trade_d'].min()} -> {nifty_df['trade_d'].max()} | "
        f"VIX: {vix_df['trade_d'].min()} -> {vix_df['trade_d'].max()}"
    )

    _evaluate_window("2.2Y Cross-Cycle Bear/Bull", stock_dfs, lot_by_sym, nifty_df, vix_df, date(2024, 9, 15), date(2026, 12, 17), args.capital)
    _evaluate_window("Last 1Y Window", stock_dfs, lot_by_sym, nifty_df, vix_df, date(2025, 12, 16), date(2026, 12, 17), args.capital)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
