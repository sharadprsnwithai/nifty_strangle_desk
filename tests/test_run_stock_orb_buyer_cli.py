"""Unit tests for scripts/run_stock_orb_buyer_desk.py CLI runner."""

from __future__ import annotations

import json
from datetime import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

import scripts.run_stock_orb_buyer_desk as cli
from stock_orb_buyer_desk.models import StockUniverseEntry, UniverseSnapshot


def test_build_parser_defaults_and_boolean_toggles() -> None:
    parser = cli.build_parser()
    parsed = parser.parse_args([])

    assert parsed.live is False
    assert parsed.paper is False
    assert parsed.lots == 1
    assert parsed.max_concurrent == 5
    assert parsed.target_pct == pytest.approx(0.50)
    assert parsed.sl_pct == pytest.approx(0.10)
    assert parsed.top_n == 20
    assert parsed.min_turnover_cr == pytest.approx(100.0)
    assert parsed.beta_lookback == 60
    assert parsed.universe_file == "data/high_beta_fno_stocks.json"
    assert parsed.universe_max_age_days == 7
    assert parsed.refresh_universe is False
    assert parsed.show_universe is False
    assert parsed.skip_0_1_dte is False
    assert parsed.max_loss == pytest.approx(0.0)
    assert parsed.entry_cutoff == "15:00"
    assert parsed.exit_time == "15:10"
    assert parsed.no_trend_filters is False
    assert parsed.min_adx == pytest.approx(20.0)
    assert parsed.no_rsi_filter is False
    assert parsed.candle_buffer == 5
    assert parsed.order_type == "LIMIT"
    assert parsed.limit_buffer_pct == pytest.approx(0.05)
    assert parsed.product == "MIS"
    assert parsed.poll == 5
    assert parsed.skip_event_days is True
    assert parsed.ignore_holidays is False
    assert parsed.once is False
    assert parsed.state_file is None

    toggled = parser.parse_args(["--no-skip-event-days", "--skip-0-1-dte", "--no-trend-filters", "--no-rsi-filter"])
    assert toggled.skip_event_days is False
    assert toggled.skip_0_1_dte is True
    assert toggled.no_trend_filters is True
    assert toggled.no_rsi_filter is True


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--live", "--paper"],
        ["--refresh-universe", "--show-universe"],
        ["--lots", "0"],
        ["--max-concurrent", "0"],
        ["--target-pct", "0"],
        ["--target-pct", "-0.2"],
        ["--sl-pct", "0"],
        ["--sl-pct", "1.0"],
        ["--sl-pct", "1.5"],
        ["--sl-pct", "-0.1"],
        ["--top-n", "0"],
        ["--min-turnover-cr", "-1"],
        ["--beta-lookback", "9"],
        ["--universe-max-age-days", "-1"],
        ["--poll", "0"],
        ["--candle-buffer", "-1"],
        ["--limit-buffer-pct", "-0.01"],
        ["--entry-cutoff", "not-a-time"],
        ["--exit-time", "25:99"],
    ],
)
def test_cli_rejects_invalid_arguments(bad_args: List[str], tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        cli.main([*bad_args, "--log-dir", str(tmp_path)])


def test_once_with_live_returns_exit_code_2_without_connecting(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    kite_called = False

    def _forbid_kite(**kwargs: Any) -> Any:
        nonlocal kite_called
        kite_called = True
        raise AssertionError("get_kite_client should not be called for --once --live")

    monkeypatch.setattr(cli, "setup_logging", lambda **kw: None)
    monkeypatch.setattr(cli, "get_kite_client", _forbid_kite)

    rc = cli.main(["--live", "--once", "--log-dir", str(tmp_path)])
    assert rc == 2
    assert kite_called is False


def test_show_universe_prints_persisted_table_without_kite(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    universe_path = tmp_path / "high_beta_fno_stocks.json"
    snapshot = UniverseSnapshot(
        updated_at="2026-12-08T08:30:00+05:30",
        benchmark="NSE:NIFTY 50",
        lookback_days=60,
        min_turnover_cr=100.0,
        top_n=20,
        stocks=[
            StockUniverseEntry(
                symbol="TATAMOTORS",
                nse_token=884737,
                beta=1.64,
                avg_turnover_cr=1450.25,
                last_close=782.40,
                lot_size=550,
            ),
            StockUniverseEntry(
                symbol="DLF",
                nse_token=3771393,
                beta=1.51,
                avg_turnover_cr=820.10,
                last_close=845.00,
                lot_size=825,
            ),
        ],
    )
    universe_path.write_text(json.dumps(snapshot.to_dict()), encoding="utf-8")

    monkeypatch.setattr(cli, "setup_logging", lambda **kw: None)
    monkeypatch.setattr(
        cli,
        "get_kite_client",
        lambda **kw: (_ for _ in ()).throw(AssertionError("Kite login must not run for --show-universe")),
    )

    rc = cli.main(["--show-universe", "--universe-file", str(universe_path), "--log-dir", str(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "TATAMOTORS" in out
    assert "DLF" in out
    assert "1.64" in out
    assert "550" in out


def test_show_universe_returns_1_when_missing_or_empty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "setup_logging", lambda **kw: None)

    missing_path = tmp_path / "missing.json"
    rc_missing = cli.main(["--show-universe", "--universe-file", str(missing_path), "--log-dir", str(tmp_path)])
    assert rc_missing == 1
    assert "missing.json" in capsys.readouterr().out

    empty_path = tmp_path / "empty.json"
    empty_path.write_text(json.dumps(UniverseSnapshot(stocks=[]).to_dict()), encoding="utf-8")
    rc_empty = cli.main(["--show-universe", "--universe-file", str(empty_path), "--log-dir", str(tmp_path)])
    assert rc_empty == 1
    assert "empty.json" in capsys.readouterr().out


def test_refresh_universe_connects_outside_market_hours_and_prints_table(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: Dict[str, Any] = {}
    fake_kite = object()
    universe_path = tmp_path / "refreshed.json"

    class FakeScreener:
        def __init__(self, config: Any, universe_file: Path) -> None:
            captured["screener_config"] = config
            captured["universe_file"] = Path(universe_file)

        def refresh(self, kite: Any) -> UniverseSnapshot:
            captured["refresh_kite"] = kite
            return UniverseSnapshot(
                updated_at="2026-12-08T08:45:00+05:30",
                top_n=10,
                lookback_days=45,
                min_turnover_cr=150.0,
                stocks=[
                    StockUniverseEntry(
                        symbol="HAL",
                        nse_token=589569,
                        beta=1.72,
                        avg_turnover_cr=1920.5,
                        last_close=4210.0,
                        lot_size=150,
                    )
                ],
            )

    def _fake_get_kite(**kwargs: Any) -> Any:
        captured["kite_kwargs"] = kwargs
        return fake_kite

    monkeypatch.setattr(cli, "setup_logging", lambda **kw: None)
    monkeypatch.setattr(cli, "get_kite_client", _fake_get_kite)
    monkeypatch.setattr(cli, "HighBetaScreener", FakeScreener)

    rc = cli.main(
        [
            "--refresh-universe",
            "--top-n",
            "10",
            "--min-turnover-cr",
            "150",
            "--beta-lookback",
            "45",
            "--universe-file",
            str(universe_path),
            "--log-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    assert captured["kite_kwargs"] == {
        "config": None,
        "check_market_hours": False,
        "ignore_holidays": True,
    }
    assert captured["refresh_kite"] is fake_kite
    assert captured["universe_file"] == universe_path
    cfg = captured["screener_config"]
    assert (cfg.top_n, cfg.min_turnover_cr, cfg.beta_lookback_days) == (10, 150.0, 45)
    out = capsys.readouterr().out
    assert "HAL" in out
    assert "1.72" in out


def test_once_paper_wires_desk_and_executes_single_step(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: Dict[str, Any] = {}

    class FakeKite:
        def instruments(self, exchange: str) -> List[Dict[str, Any]]:
            captured["exchange"] = exchange
            return [{"name": "TATAMOTORS", "instrument_type": "CE"}]

    fake_kite = FakeKite()

    class FakeOrderManager:
        def __init__(self, mode: str, kite: Any, product: str) -> None:
            self.mode = mode
            self.kite = kite
            self.product = product
            captured["om"] = {"mode": mode, "kite": kite, "product": product}

    class FakeScreener:
        def __init__(self, config: Any, universe_file: Path) -> None:
            captured["screener"] = {"config": config, "universe_file": Path(universe_file)}

    class FakeDesk:
        def __init__(self, **kwargs: Any) -> None:
            captured["desk_init"] = kwargs

        def step(self, kite: Any, instruments: Any, **kwargs: Any) -> str:
            captured["step_kite"] = kite
            captured["step_instruments"] = instruments
            captured["step_kwargs"] = kwargs
            return "IDLE"

    monkeypatch.setattr(cli, "setup_logging", lambda **kw: None)
    monkeypatch.setattr(cli, "load_config", lambda: SimpleNamespace(telegram_bot_token="tok", telegram_chat_id="cid"))
    monkeypatch.setattr(cli, "get_kite_client", lambda **kw: fake_kite)
    monkeypatch.setattr(cli, "TelegramNotifier", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(cli, "OrderManager", FakeOrderManager)
    monkeypatch.setattr(cli, "HighBetaScreener", FakeScreener)
    monkeypatch.setattr(cli, "StockOrbBuyerDesk", FakeDesk)

    state_path = tmp_path / "buyer_state.json"
    universe_path = tmp_path / "universe.json"
    rc = cli.main(
        [
            "--paper",
            "--once",
            "--lots",
            "2",
            "--max-concurrent",
            "4",
            "--target-pct",
            "0.60",
            "--sl-pct",
            "0.12",
            "--skip-0-1-dte",
            "--max-loss",
            "25000",
            "--entry-cutoff",
            "14:45",
            "--exit-time",
            "15:12",
            "--no-trend-filters",
            "--min-adx",
            "25",
            "--no-rsi-filter",
            "--candle-buffer",
            "6",
            "--order-type",
            "MARKET",
            "--limit-buffer-pct",
            "0.04",
            "--product",
            "NRML",
            "--no-skip-event-days",
            "--state-file",
            str(state_path),
            "--universe-file",
            str(universe_path),
            "--log-dir",
            str(tmp_path),
        ]
    )

    assert rc == 0
    assert captured["om"] == {"mode": "PAPER", "kite": None, "product": "NRML"}
    assert captured["exchange"] == "NFO"
    assert captured["desk_init"]["state_file"] == state_path
    assert captured["desk_init"]["universe_file"] == universe_path
    cfg = captured["desk_init"]["config"]
    assert cfg.lots == 2
    assert cfg.max_concurrent == 4
    assert cfg.target_pct == pytest.approx(0.60)
    assert cfg.sl_pct == pytest.approx(0.12)
    assert cfg.entry_cutoff_time == time(14, 45)
    assert cfg.exit_cutoff_time == time(15, 12)
    assert cfg.use_trend_filters is False
    assert cfg.use_rsi_filter is False
    assert cfg.skip_event_days is False

    step_kw = captured["step_kwargs"]
    assert step_kw["lots"] == 2
    assert step_kw["max_concurrent"] == 4
    assert step_kw["target_pct"] == pytest.approx(0.60)
    assert step_kw["sl_pct"] == pytest.approx(0.12)
    assert step_kw["max_loss_rs"] == pytest.approx(25000.0)
    assert step_kw["order_type"] == "MARKET"


def test_continuous_live_mode_passes_kite_to_order_manager_and_runs_loop(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: Dict[str, Any] = {}
    fake_kite = object()

    class FakeOrderManager:
        def __init__(self, mode: str, kite: Any, product: str) -> None:
            self.mode = mode
            self.kite = kite
            self.product = product
            captured["om"] = {"mode": mode, "kite": kite, "product": product}

    class FakeDesk:
        def __init__(self, **kwargs: Any) -> None:
            captured["desk_init"] = kwargs

        def run_loop(self, kite: Any, **kwargs: Any) -> None:
            captured["loop_kite"] = kite
            captured["loop_kwargs"] = kwargs

    monkeypatch.setattr(cli, "setup_logging", lambda **kw: None)
    monkeypatch.setattr(cli, "load_config", lambda: SimpleNamespace(telegram_bot_token="", telegram_chat_id=""))
    monkeypatch.setattr(cli, "get_kite_client", lambda **kw: fake_kite)
    monkeypatch.setattr(cli, "TelegramNotifier", lambda **kw: None)
    monkeypatch.setattr(cli, "OrderManager", FakeOrderManager)
    monkeypatch.setattr(cli, "HighBetaScreener", lambda **kw: object())
    monkeypatch.setattr(cli, "StockOrbBuyerDesk", FakeDesk)

    rc = cli.main(["--live", "--poll", "7", "--ignore-holidays", "--log-dir", str(tmp_path)])
    assert rc == 0
    assert captured["om"] == {"mode": "LIVE", "kite": fake_kite, "product": "MIS"}
    assert captured["loop_kite"] is fake_kite
    assert captured["loop_kwargs"]["poll_seconds"] == 7
    assert captured["loop_kwargs"]["ignore_holidays"] is True
