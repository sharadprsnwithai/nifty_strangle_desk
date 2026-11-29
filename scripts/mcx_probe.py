"""Read-only Kite MCX option chain, liquidity, and spread-geometry probe.

Measures real MCX option chain liquidity, strike coverage, Black-76 deltas,
and executable credit/width ratios without placing any orders.
Writes results to data/mcx_probe_report.json.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from kiteconnect import KiteConnect

IST = ZoneInfo("Asia/Kolkata")
DEFAULT_WATCHLIST = ["CRUDEOILM", "NATGASMINI", "GOLDM", "SILVERM"]
RISK_FREE_RATE = 0.065


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def black76_price(f: float, k: float, t: float, vol: float, opt_type: str, r: float = RISK_FREE_RATE) -> float:
    if t <= 0 or vol <= 0 or f <= 0 or k <= 0:
        return 0.0
    sqrt_t = math.sqrt(t)
    d1 = (math.log(f / k) + 0.5 * vol * vol * t) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    df = math.exp(-r * t)
    if opt_type == "CE":
        return df * (f * _norm_cdf(d1) - k * _norm_cdf(d2))
    return df * (k * _norm_cdf(-d2) - f * _norm_cdf(-d1))


def black76_abs_delta(f: float, k: float, t: float, vol: float, opt_type: str, r: float = RISK_FREE_RATE) -> float:
    if t <= 0 or vol <= 0 or f <= 0 or k <= 0:
        return 0.0
    d1 = (math.log(f / k) + 0.5 * vol * vol * t) / (vol * math.sqrt(t))
    df = math.exp(-r * t)
    if opt_type == "CE":
        return df * _norm_cdf(d1)
    return df * _norm_cdf(-d1)


def solve_iv_bisection(
    mid: float,
    f: float,
    k: float,
    t: float,
    opt_type: str,
    r: float = RISK_FREE_RATE,
    tick_size: float = 0.05,
) -> Optional[float]:
    if t <= 0 or f <= 0 or k <= 0 or mid < max(3 * tick_size, 1e-6):
        return None
    df = math.exp(-r * t)
    intrinsic = df * max(0.0, (f - k) if opt_type == "CE" else (k - f))
    if mid <= intrinsic:
        return None
    lo, hi = 0.01, 3.0
    if black76_price(f, k, t, lo, opt_type, r) > mid or black76_price(f, k, t, hi, opt_type, r) < mid:
        return None
    for _ in range(60):
        mid_v = 0.5 * (lo + hi)
        px = black76_price(f, k, t, mid_v, opt_type, r)
        if abs(px - mid) < 1e-4:
            return mid_v
        if px < mid:
            lo = mid_v
        else:
            hi = mid_v
    return 0.5 * (lo + hi)


def _best_bid_ask(quote: dict[str, Any]) -> tuple[float, float]:
    depth = quote.get("depth") or {}
    buys = depth.get("buy") or []
    sells = depth.get("sell") or []
    bid = float(buys[0]["price"]) if buys and buys[0].get("price", 0) > 0 else 0.0
    ask = float(sells[0]["price"]) if sells and sells[0].get("price", 0) > 0 else 0.0
    return bid, ask


def probe_symbol(kite: KiteConnect, instruments: list[dict], symbol: str, now_ist: datetime) -> dict[str, Any]:
    opts = [
        r for r in instruments
        if r.get("name") == symbol and r.get("instrument_type") in ("CE", "PE") and r.get("expiry")
    ]
    futs = [
        r for r in instruments
        if r.get("name") == symbol and r.get("instrument_type") == "FUT" and r.get("expiry")
    ]
    if not opts or not futs:
        return {"symbol": symbol, "status": "NO_INSTRUMENTS"}

    today = now_ist.date()
    expiries = sorted({r["expiry"] for r in opts if r["expiry"] >= today})
    if not expiries:
        return {"symbol": symbol, "status": "NO_ACTIVE_EXPIRY"}

    target_exp = next((e for e in expiries if (e - today).days >= 2), expiries[0])
    dte = max((target_exp - today).days, 1)
    t_years = dte / 365.0

    matching_futs = sorted([f for f in futs if f["expiry"] >= target_exp], key=lambda x: x["expiry"])
    if not matching_futs:
        return {"symbol": symbol, "status": "NO_MATCHING_FUTURE"}
    fut = matching_futs[0]
    fut_key = f"MCX:{fut['tradingsymbol']}"

    time.sleep(1.05)  # Respect 1 req/s quote limit
    fut_q = kite.quote([fut_key]).get(fut_key, {})
    fut_ltp = float(fut_q.get("last_price") or 0.0)
    if fut_ltp <= 0:
        return {"symbol": symbol, "status": "NO_FUTURE_LTP", "future": fut["tradingsymbol"]}

    exp_opts = [r for r in opts if r["expiry"] == target_exp]
    strikes = sorted({float(r["strike"]) for r in exp_opts})
    strike_step = min((b - a for a, b in zip(strikes, strikes[1:]) if b > a), default=0.0)
    otm_pct_range = (
        round((strikes[-1] - fut_ltp) / fut_ltp * 100.0, 2) if strikes else 0.0,
        round((fut_ltp - strikes[0]) / fut_ltp * 100.0, 2) if strikes else 0.0,
    )

    # Filter OTM options within +-15% of futures price to keep quote batch compact
    otm_opts = [
        r for r in exp_opts
        if abs(float(r["strike"]) - fut_ltp) / fut_ltp <= 0.15
        and ((r["instrument_type"] == "CE" and float(r["strike"]) >= fut_ltp)
             or (r["instrument_type"] == "PE" and float(r["strike"]) <= fut_ltp))
    ]
    keys = [f"MCX:{r['tradingsymbol']}" for r in otm_opts[:80]]
    quotes: dict[str, Any] = {}
    for i in range(0, len(keys), 50):
        time.sleep(1.05)
        quotes.update(kite.quote(keys[i:i + 50]))

    spread_pcts: list[float] = []
    spread_ticks: list[float] = []
    quoted_rows: list[dict[str, Any]] = []
    for r in otm_opts[:80]:
        q = quotes.get(f"MCX:{r['tradingsymbol']}")
        if not q:
            continue
        bid, ask = _best_bid_ask(q)
        if bid <= 0 or ask <= 0 or ask < bid:
            continue
        mid = 0.5 * (bid + ask)
        tick = float(r.get("tick_size") or 0.05)
        sp_pct = (ask - bid) / mid * 100.0
        sp_tks = (ask - bid) / tick
        spread_pcts.append(sp_pct)
        spread_ticks.append(sp_tks)
        iv = solve_iv_bisection(mid, fut_ltp, float(r["strike"]), t_years, r["instrument_type"], tick_size=tick)
        delta = black76_abs_delta(fut_ltp, float(r["strike"]), t_years, iv, r["instrument_type"]) if iv else None
        quoted_rows.append({
            "tradingsymbol": r["tradingsymbol"],
            "type": r["instrument_type"],
            "strike": float(r["strike"]),
            "bid": bid,
            "ask": ask,
            "mid": mid,
            "iv": iv,
            "abs_delta": delta,
            "oi": int(q.get("oi") or 0),
            "volume": int(q.get("volume") or 0),
        })

    # Compute executable credit/width for 20-30 delta shorts with 2-3 strike wings
    credit_widths: list[float] = []
    for opt_type in ("CE", "PE"):
        side_rows = sorted(
            [x for x in quoted_rows if x["type"] == opt_type],
            key=lambda x: x["strike"],
            reverse=(opt_type == "PE"),  # OTM order: closest to ATM -> further OTM
        )
        for idx, short in enumerate(side_rows):
            d = short["abs_delta"]
            if d is None or not (0.20 <= d <= 0.30):
                continue
            for wing_off in (2, 3):
                if idx + wing_off >= len(side_rows):
                    continue
                wing = side_rows[idx + wing_off]
                width = abs(wing["strike"] - short["strike"])
                credit = short["bid"] - wing["ask"]
                if width > 0 and credit > 0:
                    credit_widths.append(credit / width)

    deltas = [x["abs_delta"] for x in quoted_rows if x["abs_delta"] is not None]
    return {
        "symbol": symbol,
        "status": "OK",
        "expiry": target_exp.isoformat(),
        "dte": dte,
        "future": fut["tradingsymbol"],
        "future_ltp": fut_ltp,
        "lot_size": int(exp_opts[0].get("lot_size") or 0),
        "tick_size": float(exp_opts[0].get("tick_size") or 0.0),
        "strike_step": strike_step,
        "listed_otm_range_pct": {"call_max_pct": otm_pct_range[0], "put_max_pct": otm_pct_range[1]},
        "quoted_otm_count": len(quoted_rows),
        "deepest_quoted_abs_delta": round(min(deltas), 3) if deltas else None,
        "median_spread_pct": round(statistics.median(spread_pcts), 2) if spread_pcts else None,
        "median_spread_ticks": round(statistics.median(spread_ticks), 1) if spread_ticks else None,
        "spread_summary": {
            "candidate_count": len(credit_widths),
            "p25_credit_width": round(sorted(credit_widths)[len(credit_widths) // 4], 3) if len(credit_widths) >= 4 else (round(min(credit_widths), 3) if credit_widths else None),
            "median_credit_width": round(statistics.median(credit_widths), 3) if credit_widths else None,
        },
    }


def main() -> int:
    load_dotenv()
    api_key = os.getenv("KITE_API_KEY", "")
    access_token = os.getenv("KITE_ACCESS_TOKEN", "")
    if not api_key or not access_token:
        print("Missing KITE_API_KEY or KITE_ACCESS_TOKEN in environment/.env")
        return 1

    kite = KiteConnect(api_key=api_key)
    kite.set_access_token(access_token)
    instruments = kite.instruments("MCX")
    now_ist = datetime.now(IST)
    watchlist = [s.strip().upper() for s in os.getenv("MCX_WATCHLIST", ",".join(DEFAULT_WATCHLIST)).split(",") if s.strip()]

    results = [probe_symbol(kite, instruments, sym, now_ist) for sym in watchlist]
    report = {"generated_at": now_ist.isoformat(), "results": results}

    out_path = Path("data/mcx_probe_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
