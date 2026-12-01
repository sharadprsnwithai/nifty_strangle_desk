"""Search for improvements to the NIFTY 30m ORB directional option-selling desk.

Walk-forward discipline: every variant is run on the full 3y of 5m NIFTY + real
5m INDIA VIX, but variants are CHOSEN on the in-sample years only
(< --oos-start) and then reported on the untouched out-of-sample year.

Usage:
    python scripts/fetch_nifty_vix_5m.py            # once
    python scripts/research_orb_improvements.py [--oos-start 2025-12-01] [--workers 6]

Outputs: data/orb_research/{gates.csv, management.csv, finalists.csv, trades_*.csv}
"""
import argparse
import os
import sys
from datetime import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath("."))
from scripts.backtest_directional_orb import run_directional_orb_backtest  # noqa: E402

DATA = Path("data/nifty_vix_5m.parquet")
OUT_DIR = Path("data/orb_research")

# Live desk (scripts/run_directional_orb_desk.py defaults + 09:45 OPENING_RANGE_V1 gate)
LIVE = dict(
    orb_end_time=time(9, 45), entry_cutoff_time=time(13, 30), exit_cutoff_time=time(15, 15),
    otm_offset=100, hedge_width=0, leg_sl_pct=0.50, trail_to_cost_decay_pct=0.30,
    target_decay_pct=0.75, use_ema_exit=False, min_adx=20.0, max_orb_width_pct=0.65,
    min_orb_width_pct=0.60, regime_min_adx=18.0, use_rsi_filter=True, max_loss_rs=15000.0,
    lots=5, slippage=0.50, intrabar_exits=True,
)

_DF = None
_OOS = None


def _init(df: pd.DataFrame, oos_start: str) -> None:
    global _DF, _OOS
    _DF, _OOS = df, pd.Timestamp(oos_start).date()


def metrics(trades: list[dict]) -> dict:
    if not trades:
        return {"trades": 0, "net": 0.0, "max_dd": 0.0, "net_to_dd": 0.0, "win_pct": 0.0,
                "avg": 0.0, "worst": 0.0}
    pnl = np.array([t["net_pnl"] for t in trades], dtype=float)
    cum = np.cumsum(pnl)
    dd = float(np.max(np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:] - cum))
    net = float(pnl.sum())
    return {
        "trades": int(len(pnl)), "net": round(net, 0), "max_dd": round(dd, 0),
        "net_to_dd": round(net / dd, 2) if dd > 0 else (99.0 if net > 0 else 0.0),
        "win_pct": round(float((pnl > 0).mean() * 100), 1), "avg": round(float(pnl.mean()), 0),
        "worst": round(float(pnl.min()), 0),
    }


def evaluate(job: tuple[str, dict]) -> dict:
    name, params = job
    res = run_directional_orb_backtest(_DF, **params)
    trades = res["trades"]
    ins = [t for t in trades if pd.Timestamp(t["date"]).date() < _OOS]
    oos = [t for t in trades if pd.Timestamp(t["date"]).date() >= _OOS]
    row = {"variant": name}
    row.update({f"is_{k}": v for k, v in metrics(ins).items()})
    row.update({f"oos_{k}": v for k, v in metrics(oos).items()})
    row["params"] = {k: (v.strftime("%H:%M") if isinstance(v, time) else v) for k, v in params.items()}
    row["_trades"] = trades
    return row


def run_jobs(jobs: list[tuple[str, dict]], df: pd.DataFrame, oos_start: str, workers: int) -> list[dict]:
    with Pool(workers, initializer=_init, initargs=(df, oos_start)) as pool:
        return pool.map(evaluate, jobs, chunksize=1)


def score(row: dict, min_trades: int) -> float:
    if row["is_trades"] < min_trades or row["is_net"] <= 0:
        return -1e9
    return row["is_net_to_dd"]


def table(rows: list[dict], cols: list[str]) -> str:
    return pd.DataFrame([{c: r[c] for c in cols} for r in rows]).to_string(index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oos-start", default="2025-12-01")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--min-is-trades", type=int, default=60)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(DATA)
    print(f"Loaded {len(df)} 5m bars {df['date'].min()} -> {df['date'].max()} | OOS from {args.oos_start}")
    cols = ["variant", "is_trades", "is_net", "is_max_dd", "is_net_to_dd", "is_win_pct",
            "oos_trades", "oos_net", "oos_max_dd", "oos_net_to_dd", "oos_win_pct", "oos_worst"]

    # 0) baselines
    base_jobs = [
        ("LIVE desk (regime band 0.60-0.65%, RSI, intrabar)", dict(LIVE)),
        ("LIVE desk, bar-close exits (old backtest style)", {**LIVE, "intrabar_exits": False}),
        ("LIVE without 0.60-0.65% regime band", {**LIVE, "min_orb_width_pct": 0.0, "regime_min_adx": 0.0}),
    ]
    base = run_jobs(base_jobs, df, args.oos_start, args.workers)
    print("\n=== Baselines (Rs, 5 lots) ===")
    print(table(base, cols))

    # 1) entry-gate grid with live trade management
    gate_jobs = []
    for max_w in (0.5, 0.65, 0.8, 1.0, 0.0):
        for min_w in (0.0, 0.3):
            for adx in (0.0, 20.0, 25.0):
                for rsi in (True, False):
                    name = f"gate maxW={max_w or 'none'} minW={min_w} ADX>={adx:g} RSI={'on' if rsi else 'off'}"
                    gate_jobs.append((name, {**LIVE, "max_orb_width_pct": max_w, "min_orb_width_pct": min_w,
                                             "regime_min_adx": 0.0, "min_adx": adx, "use_rsi_filter": rsi}))
    gates = run_jobs(gate_jobs, df, args.oos_start, args.workers)
    for g in gates:
        g["score"] = score(g, args.min_is_trades)
    gates.sort(key=lambda r: r["score"], reverse=True)
    pd.DataFrame([{k: v for k, v in g.items() if k != "_trades"} for g in gates]).to_csv(OUT_DIR / "gates.csv", index=False)
    print("\n=== Top 8 entry gates (chosen on in-sample net/DD) ===")
    print(table(gates[:8], cols))

    # 2) trade-management grid on the top 3 gates
    mgmt_jobs = []
    for rank, g in enumerate(gates[:3], start=1):
        gp = {k: v for k, v in g["params"].items()}
        gp = {**LIVE, **{k: gp[k] for k in ("max_orb_width_pct", "min_orb_width_pct", "min_adx", "use_rsi_filter")}}
        for otm in (0, 100, 200):
            for sl in (0.3, 0.5, 0.7):
                for trail in (0.3, 1.0):
                    for tgt in (0.5, 0.75, 0.9):
                        for cutoff in (time(11, 30), time(13, 30)):
                            name = (f"G{rank} OTM{otm} SL{int(sl * 100)} trail{'none' if trail >= 1 else int(trail * 100)} "
                                    f"tgt{int(tgt * 100)} cut{cutoff.strftime('%H%M')}")
                            mgmt_jobs.append((name, {**gp, "otm_offset": otm, "leg_sl_pct": sl,
                                                     "trail_to_cost_decay_pct": trail, "target_decay_pct": tgt,
                                                     "entry_cutoff_time": cutoff}))
    print(f"\nRunning {len(mgmt_jobs)} trade-management variants...")
    mgmt = run_jobs(mgmt_jobs, df, args.oos_start, args.workers)
    for m in mgmt:
        m["score"] = score(m, args.min_is_trades)
    mgmt.sort(key=lambda r: r["score"], reverse=True)
    pd.DataFrame([{k: v for k, v in m.items() if k != "_trades"} for m in mgmt]).to_csv(OUT_DIR / "management.csv", index=False)
    print("\n=== Top 10 full variants (chosen on in-sample net/DD), with untouched out-of-sample ===")
    print(table(mgmt[:10], cols))

    # 3) finalists: hedged versions of the top pick for margin efficiency
    best = mgmt[0]
    bp = {**LIVE, **{k: (time.fromisoformat(v) if k.endswith("_time") else v) for k, v in best["params"].items()}}
    hedge_jobs = [(f"BEST + {w}pt hedge wing", {**bp, "hedge_width": w}) for w in (200, 300)]
    hedged = run_jobs(hedge_jobs, df, args.oos_start, args.workers)
    finalists = base + gates[:1] + mgmt[:3] + hedged
    pd.DataFrame([{k: v for k, v in f.items() if k != "_trades"} for f in finalists]).to_csv(OUT_DIR / "finalists.csv", index=False)
    print("\n=== Finalists ===")
    print(table(finalists, cols))
    for label, row in (("live", base[0]), ("best", best)):
        pd.DataFrame(row["_trades"]).to_csv(OUT_DIR / f"trades_{label}.csv", index=False)
    print(f"\nBest variant params: {best['params']}")
    print(f"Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
