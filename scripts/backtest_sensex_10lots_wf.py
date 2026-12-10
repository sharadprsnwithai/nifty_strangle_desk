"""Walk-forward 1-year backtest for SENSEX Rolling (till 14:15) at 10 lots."""

from __future__ import annotations

import os
import sys
from collections import defaultdict
from datetime import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.backtest_roof_floor_1m import dataframe_to_bars_by_day  # noqa: E402
from strategy.costs import calculate_trade_costs  # noqa: E402
from strategy.roof_floor_reversal import RoofFloorConfig, TradeRecord, run_backtest  # noqa: E402

LOT_SIZE = 20
LOTS = 10
QTY = LOT_SIZE * LOTS  # 200 units (current Dec 2026 BFO SENSEX lot size)


def futures_trade_costs_inr(
    t: TradeRecord,
    qty: int = QTY,
    slippage_pts_per_leg: float = 2.5,
) -> tuple[float, float, float]:
    """Return (gross_inr, total_costs_inr, net_inr) for a SENSEX futures trade."""
    gross_inr = t.pnl_points * qty
    buy_val = (t.entry_price if t.side == "LONG" else t.exit_price) * qty
    sell_val = (t.exit_price if t.side == "LONG" else t.entry_price) * qty
    turnover = buy_val + sell_val

    brokerage = 40.0  # Rs 20 per order
    stt = 0.0002 * sell_val  # 0.02% on sell side for futures
    exch_fee = 0.00002 * turnover  # ~0.002% exchange + clearing
    sebi_fee = 0.000001 * turnover  # Rs 10 / crore
    stamp = 0.00002 * buy_val  # 0.002% on buy side for futures
    gst = 0.18 * (brokerage + exch_fee + sebi_fee)
    slippage = slippage_pts_per_leg * 2.0 * qty

    total_costs = brokerage + stt + exch_fee + sebi_fee + stamp + gst + slippage
    return gross_inr, total_costs, gross_inr - total_costs


def option_trade_costs_inr(
    t: TradeRecord,
    qty: int = QTY,
    delta: float = 0.65,
    base_prem: float = 800.0,
    slippage_pts_per_leg: float = 2.0,
    theta_pts_per_hr: float = 1.5,
) -> tuple[float, float, float]:
    """Return (gross_inr, total_costs_inr, net_inr) for an ITM/Next-Wk option buyer."""
    hold_hrs = (t.exit_time - t.entry_time).total_seconds() / 3600.0
    opt_move = t.pnl_points * delta - theta_pts_per_hr * hold_hrs
    exit_prem = max(0.05, base_prem + opt_move)
    c = calculate_trade_costs(
        entry_price=exit_prem,
        exit_price=base_prem,
        quantity=qty,
        slippage_per_share=slippage_pts_per_leg,
    )
    return c["gross_pnl"], c["total_costs"], c["net_pnl"]


def main() -> None:
    roll_end = time(14, 15, 0)
    if "--roll-end" in sys.argv:
        idx = sys.argv.index("--roll-end")
        if idx + 1 < len(sys.argv):
            roll_end = time.fromisoformat(sys.argv[idx + 1])
    opt_mode = "--option-buying" in sys.argv

    df = pd.read_parquet("data/sensex_5m_1y.parquet")
    bars_by_day = dataframe_to_bars_by_day(df, "SENSEX")
    cfg = RoofFloorConfig(rolling_anchor=True, rolling_anchor_end_time=roll_end)
    summary = run_backtest("SENSEX", bars_by_day, cfg)

    by_month: dict[str, list[TradeRecord]] = defaultdict(list)
    for t in summary.trades:
        by_month[t.session_date.strftime("%Y-%m")].append(t)

    mode_desc = (
        "ITM/Next-Wk OptBuy (d=0.65, prem=800, slip=2.0/leg, theta=1.5/hr)"
        if opt_mode
        else "Futures (Slippage: 2.5 pts/leg = 5 pts RT)"
    )
    print(
        f"SENSEX Rolling (till {roll_end.strftime('%H:%M')}) Walk-Forward | "
        f"{summary.start_date} to {summary.end_date} ({summary.trading_days} days) | "
        f"10 Lots = {QTY} Qty | {mode_desc}"
    )
    header = (
        f"{'Month':<8} {'Trades':>6} {'Win':>4} {'Loss':>4} {'Win%':>6} "
        f"{'Gross(pts)':>11} {'TotalR':>8} {'Gross(INR)':>13} {'Costs(INR)':>11} {'Net(INR)':>13}"
    )
    print(header)
    print("-" * len(header))

    tot_gross_inr = 0.0
    tot_costs_inr = 0.0
    tot_net_inr = 0.0

    for month in sorted(by_month.keys()):
        trades = by_month[month]
        wins = sum(1 for t in trades if t.pnl_points > 0)
        losses = len(trades) - wins
        win_pct = wins / len(trades) * 100.0
        gross_pts = sum(t.pnl_points for t in trades)
        total_r = sum(t.r_multiple for t in trades)

        m_gross = 0.0
        m_costs = 0.0
        m_net = 0.0
        for t in trades:
            g, c, n = (
                option_trade_costs_inr(t) if opt_mode else futures_trade_costs_inr(t)
            )
            m_gross += g
            m_costs += c
            m_net += n

        tot_gross_inr += m_gross
        tot_costs_inr += m_costs
        tot_net_inr += m_net

        print(
            f"{month:<8} {len(trades):>6} {wins:>4} {losses:>4} {win_pct:>5.1f}% "
            f"{gross_pts:>11.2f} {total_r:>8.2f} {m_gross:>13,.0f} {m_costs:>11,.0f} {m_net:>13,.0f}"
        )

    print("-" * len(header))
    print(
        f"{'TOTAL':<8} {summary.total_trades:>6} {summary.wins:>4} {summary.losses:>4} "
        f"{summary.win_rate_pct:>5.1f}% {summary.total_pnl_points:>11.2f} {summary.total_r:>8.2f} "
        f"{tot_gross_inr:>13,.0f} {tot_costs_inr:>11,.0f} {tot_net_inr:>13,.0f}"
    )
    print(
        f"\nProfit Factor (Gross): {summary.profit_factor:.2f} | "
        f"Max DD: {summary.max_drawdown_points:.2f} pts (INR {summary.max_drawdown_points * QTY:,.0f} gross) | "
        f"Avg R/trade: {summary.avg_r:.2f}R"
    )

    out_csv = Path("data/sensex_10lots_1y_rolling_trades.csv")
    rows = []
    for t in summary.trades:
        g, c, n = option_trade_costs_inr(t) if opt_mode else futures_trade_costs_inr(t)
        rows.append(
            {
                "session_date": t.session_date.isoformat(),
                "side": t.side,
                "zone": t.zone,
                "entry_time": t.entry_time.strftime("%Y-%m-%d %H:%M:%S"),
                "exit_time": t.exit_time.strftime("%Y-%m-%d %H:%M:%S"),
                "entry_price": round(t.entry_price, 2),
                "sl": round(t.sl, 2),
                "target": round(t.target, 2),
                "exit_price": round(t.exit_price, 2),
                "exit_reason": t.exit_reason,
                "pnl_points": round(t.pnl_points, 2),
                "r_multiple": round(t.r_multiple, 2),
                "gross_inr": round(g, 2),
                "costs_inr": round(c, 2),
                "net_inr": round(n, 2),
            }
        )
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved {len(rows)} trades to {out_csv}")


if __name__ == "__main__":
    main()
