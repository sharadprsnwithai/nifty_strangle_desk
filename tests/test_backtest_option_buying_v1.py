"""Unit tests for scripts/backtest_option_buying_v1.py (v1.1.0 spec)."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta

import pandas as pd

from scripts.backtest_option_buying_v1 import (
    OptionBuyingConfig,
    _calculate_option_buy_costs,
    _eval_pcr_bias,
    run_option_buying_backtest,
)


def _make_bull_bars(d: date, n_warmup_days: int = 2) -> pd.DataFrame:
    rows = []
    for day_off in range(n_warmup_days, 0, -1):
        wd = d - timedelta(days=day_off)
        cur = datetime.combine(wd, time(9, 15))
        while cur <= datetime.combine(wd, time(15, 20)):
            rows.append(
                {
                    "date": cur,
                    "open": 25000.0,
                    "high": 25015.0,
                    "low": 24985.0,
                    "close": 25000.0,
                    "volume": 1000,
                    "vix": 14.0,
                    "pcr": 1.0,
                    "adv": 25,
                    "dec": 25,
                }
            )
            cur += timedelta(minutes=5)

    cur = datetime.combine(d, time(9, 15))
    px = 25000.0
    while cur <= datetime.combine(d, time(15, 20)):
        t = cur.time()
        if t < time(9, 45):
            op, hi, lo, cl = px, px + 10.0, px - 10.0, px
            pcr, adv, dec = 1.0, 25, 25
        elif t < time(11, 30):
            op = px
            px += 35.0
            hi, lo, cl = px + 5.0, op - 2.0, px
            pcr, adv, dec = 1.25, 38, 12
        else:
            op = px
            px -= 40.0
            hi, lo, cl = op + 2.0, px - 5.0, px
            pcr, adv, dec = 0.85, 18, 32
        rows.append(
            {
                "date": cur,
                "open": op,
                "high": hi,
                "low": lo,
                "close": cl,
                "volume": 2000,
                "vix": 14.0,
                "pcr": pcr,
                "adv": adv,
                "dec": dec,
            }
        )
        cur += timedelta(minutes=5)
    return pd.DataFrame(rows)


def test_option_buy_costs_stt_on_sell_exit():
    c = _calculate_option_buy_costs(entry_price=100.0, exit_price=150.0, quantity=65, slippage_per_share=0.50)
    assert c["gross_pnl"] == 3250.0
    assert c["total_costs"] > 40.0
    assert c["net_pnl"] == round(c["gross_pnl"] - c["total_costs"], 2)


def test_pcr_bias_normal_vs_expiry():
    cfg = OptionBuyingConfig()
    assert _eval_pcr_bias(1.08, is_expiry=False, cfg=cfg) == "CALL_BIAS"
    assert _eval_pcr_bias(1.08, is_expiry=True, cfg=cfg) == "NEUTRAL"
    assert _eval_pcr_bias(1.20, is_expiry=True, cfg=cfg) == "CALL_BIAS"
    assert _eval_pcr_bias(0.85, is_expiry=True, cfg=cfg) == "PUT_BIAS"


def test_missing_pcr_blocks_when_required():
    bars = _make_bull_bars(date(2026, 11, 16)).drop(columns=["pcr"])
    res = run_option_buying_backtest(
        bars,
        config=OptionBuyingConfig(require_pcr=True, require_breadth=True),
        start_date=date(2026, 11, 16),
        end_date=date(2026, 11, 16),
    )
    assert res["trades"] == []


def test_six_factor_entry_and_invalidation():
    bars = _make_bull_bars(date(2026, 11, 16))
    res = run_option_buying_backtest(
        bars,
        config=OptionBuyingConfig(require_pcr=True, require_breadth=True),
        start_date=date(2026, 11, 16),
        end_date=date(2026, 11, 16),
    )
    assert len(res["trades"]) >= 1
    first = res["trades"][0]
    assert first["opt_type"] == "CE"
    assert first["exit_reason"] in ("TGT_HIT", "TRAIL_STOP", "VWAP_BREAK", "PCR_INVALID", "SL_HIT")


def test_expiry_day_enforces_single_trade_and_eod_1445():
    # 2026-11-17 is a Tuesday (0-DTE expiry)
    bars = _make_bull_bars(date(2026, 11, 17))
    res = run_option_buying_backtest(
        bars,
        config=OptionBuyingConfig(require_pcr=True, require_breadth=True),
        start_date=date(2026, 11, 17),
        end_date=date(2026, 11, 17),
    )
    assert len(res["trades"]) <= 1
    if res["trades"]:
        assert res["trades"][0]["is_expiry"] is True
        assert res["trades"][0]["exit_time"] <= "14:45"
