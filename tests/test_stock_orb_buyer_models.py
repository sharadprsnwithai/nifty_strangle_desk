"""Tests for stock_orb_buyer_desk models, protocol ports, and HTML formatters."""

from __future__ import annotations

from datetime import datetime, time
from typing import Any, Dict, List, Optional

from stock_orb_buyer_desk.formatter import (
    format_stock_orb_already_flat,
    format_stock_orb_broker_reconciled,
    format_stock_orb_entry,
    format_stock_orb_entry_failed,
    format_stock_orb_entry_unresolved,
    format_stock_orb_exit,
    format_stock_orb_partial_exit,
    format_stock_orb_skipped_event,
    format_universe_refreshed,
)
from stock_orb_buyer_desk.models import (
    StockOrbConfig,
    StockOrbDeskState,
    StockPositionState,
    StockUniverseEntry,
    UniverseSnapshot,
)
from stock_orb_buyer_desk.ports import BrokerFeed, StockOrderPort, UniverseRepository
from strategy.order_manager import OrderManager


def test_universe_snapshot_roundtrip_preserves_unknown_extra_keys() -> None:
    raw = {
        "updated_at": "2026-12-08T09:00:00+05:30",
        "benchmark": "NSE:NIFTY 50",
        "lookback_days": 60,
        "min_turnover_cr": 100.0,
        "top_n": 20,
        "pinned": ["HAL"],
        "excluded": ["IDEA"],
        "custom_note": "keep-me",
        "stocks": [
            {
                "symbol": "TATAMOTORS",
                "nse_token": 884737,
                "beta": 1.65,
                "avg_turnover_cr": 1400.5,
                "last_close": 780.0,
                "lot_size": 550,
                "sector": "AUTO",
            }
        ],
    }
    snap = UniverseSnapshot.from_dict(raw)
    out = snap.to_dict()
    assert out["custom_note"] == "keep-me"
    assert out["stocks"][0]["sector"] == "AUTO"
    assert out["stocks"][0]["symbol"] == "TATAMOTORS"
    assert out["stocks"][0]["nse_token"] == 884737
    assert out["pinned"] == ["HAL"]
    assert out["excluded"] == ["IDEA"]


def test_desk_state_roundtrip_preserves_positions_and_extra() -> None:
    raw = {
        "date": "2026-12-08",
        "mode": "PAPER",
        "realized_pnl": 12500.0,
        "extra_root": 42,
        "positions": {
            "RECLTD": {
                "stock": "RECLTD",
                "status": "OPEN",
                "trades_today": 1,
                "entry_price": 20.0,
                "target_price": 30.0,
                "sl_price": 18.0,
                "custom_pos_key": "abc",
            }
        },
    }
    state = StockOrbDeskState.from_dict(raw)
    out = state.to_dict()
    assert out["extra_root"] == 42
    assert out["positions"]["RECLTD"]["custom_pos_key"] == "abc"
    assert out["positions"]["RECLTD"]["target_price"] == 30.0


def test_empty_factories_and_config_defaults() -> None:
    cfg = StockOrbConfig()
    assert cfg.lots == 1
    assert cfg.max_concurrent == 5
    assert cfg.target_pct == 0.50
    assert cfg.sl_pct == 0.10
    assert cfg.skip_0_1_dte is False
    assert cfg.max_loss_rs == 0.0
    assert cfg.entry_cutoff_time == time(15, 0)
    assert cfg.exit_cutoff_time == time(15, 10)
    assert cfg.use_trend_filters is True
    assert cfg.min_adx == 20.0
    assert cfg.use_rsi_filter is True
    assert cfg.order_type == "LIMIT"
    assert cfg.limit_buffer_pct == 0.05
    assert cfg.candle_buffer_sec == 5
    assert cfg.skip_event_days is True
    assert cfg.top_n == 20
    assert cfg.min_turnover_cr == 100.0
    assert cfg.beta_lookback_days == 60
    assert cfg.universe_max_age_days == 7

    cfg_rt = StockOrbConfig.from_dict(cfg.to_dict())
    assert cfg_rt == cfg

    pos = StockPositionState.empty("HAL")
    assert pos.stock == "HAL"
    assert pos.status == "IDLE"

    desk = StockOrbDeskState.empty("2026-12-08", "PAPER")
    assert desk.date == "2026-12-08"
    assert desk.mode == "PAPER"
    assert desk.positions == {}


def test_formatters_escape_html_characters() -> None:
    entry_msg = format_stock_orb_entry(
        mode="PAPER",
        stock="M&M",
        direction="BULL",
        symbol="NFO:M&M26DEC3000CE",
        filled_qty=350,
        fill_px=100.0,
        target_px=150.0,
        sl_px=90.0,
        spot=3100.0,
        orb_low=3050.0,
        orb_high=3090.0,
        adx14=24.5,
        rsi5=62.1,
        rsi15=58.0,
    )
    assert "M&amp;M" in entry_msg
    assert "M&amp;M26DEC3000CE" in entry_msg

    exit_msg = format_stock_orb_exit(
        "PAPER", "TARGET<50>", "NFO:M&M26DEC3000CE", 350, 150.0, 100.0, 17500.0
    )
    assert "TARGET&lt;50&gt;" in exit_msg
    assert "M&amp;M26DEC3000CE" in exit_msg

    snap = UniverseSnapshot(
        updated_at="2026-12-08T09:00:00+05:30",
        benchmark="NSE:NIFTY<50>",
        stocks=[StockUniverseEntry(symbol="M&M", nse_token=1, beta=1.8, avg_turnover_cr=500.0)],
    )
    uni_msg = format_universe_refreshed(snap)
    assert "NIFTY&lt;50&gt;" in uni_msg
    assert "M&amp;M" in uni_msg

    assert "RBI&lt;Policy&gt;" in format_stock_orb_skipped_event("RBI<Policy>")
    assert "M&amp;M" in format_stock_orb_entry_failed("LIVE", "NFO:M&M", "Bad<err>")
    assert "Bad&lt;err&gt;" in format_stock_orb_entry_failed("LIVE", "NFO:M&M", "Bad<err>")
    assert "Book&lt;down&gt;" in format_stock_orb_entry_unresolved("LIVE", "NFO:M&M", "Book<down>")
    assert "M&amp;M" in format_stock_orb_partial_exit("LIVE", "NFO:M&M", 100, 200)
    assert "SL&lt;10&gt;" in format_stock_orb_already_flat("NFO:M&M", "SL<10>", -500.0)
    assert "M&amp;M" in format_stock_orb_broker_reconciled("NFO:M&M", 1250.0)


def test_ports_match_order_manager_and_fakes() -> None:
    om = OrderManager(mode="PAPER")
    assert isinstance(om, StockOrderPort)

    class FakeFeed:
        def ltp(self, *instruments: Any) -> Dict[str, Any]:
            return {}

        def historical_data(self, *args: Any, **kwargs: Any) -> Any:
            return []

        def instruments(self, exchange: Optional[str] = None) -> List[Dict[str, Any]]:
            return []

        def positions(self) -> Dict[str, Any]:
            return {"net": []}

    class FakeRepo:
        def load_or_refresh(
            self,
            kite: Any,
            nfo_instruments: Optional[List[Dict[str, Any]]] = None,
            nse_instruments: Optional[List[Dict[str, Any]]] = None,
            force_refresh: bool = False,
            now_dt: Optional[datetime] = None,
        ) -> UniverseSnapshot:
            return UniverseSnapshot()

        def refresh(
            self,
            kite: Any,
            nfo_instruments: Optional[List[Dict[str, Any]]] = None,
            nse_instruments: Optional[List[Dict[str, Any]]] = None,
            now_dt: Optional[datetime] = None,
        ) -> UniverseSnapshot:
            return UniverseSnapshot()

    assert isinstance(FakeFeed(), BrokerFeed)
    assert isinstance(FakeRepo(), UniverseRepository)
