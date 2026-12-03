from types import SimpleNamespace

import scripts.run_directional_orb_desk as cli


def test_regime_gate_is_off_by_default_and_opt_in():
    parser = cli.build_parser()
    assert parser.parse_args([]).regime_filter is False
    assert parser.parse_args(["--regime-filter"]).regime_filter is True
    assert parser.parse_args(["--no-regime-filter"]).regime_filter is False
    assert parser.parse_args([]).skip_event_days is True
    assert parser.parse_args(["--no-skip-event-days"]).skip_event_days is False


def test_main_runs_desk_without_regime_gate_or_classifier_by_default(monkeypatch, tmp_path):
    captured = {}

    class FakeDesk:
        def __init__(self, **kwargs):
            captured["init"] = kwargs
            self.state_file = tmp_path / "orb_state.json"

        def run_loop(self, **kwargs):
            captured["loop"] = kwargs

    monkeypatch.setattr(cli, "load_config", lambda: SimpleNamespace(telegram_bot_token="", telegram_chat_id=""))
    monkeypatch.setattr(cli, "get_kite_client", lambda **kw: object())
    monkeypatch.setattr(cli, "TelegramNotifier", lambda **kw: None)
    monkeypatch.setattr(cli, "OrderManager", lambda **kw: None)
    monkeypatch.setattr(cli, "setup_logging", lambda **kw: None)
    monkeypatch.setattr(cli, "DirectionalOrbDesk", FakeDesk)

    assert cli.main(["--paper", "--log-dir", str(tmp_path)]) == 0
    assert captured["loop"]["enforce_regime"] is False
    assert captured["init"]["regime_classifier"] is None
    # everything else keeps its previous defaults
    loop = captured["loop"]
    assert (loop["otm_offset"], loop["leg_sl_pct"], loop["min_adx"], loop["max_orb_width_pct"]) == (100, 0.5, 20.0, 0.65)
    assert loop["use_rsi_filter"] is True and loop["max_loss_rs"] == 15000.0


def test_no_telegram_disables_notifier(monkeypatch, tmp_path):
    captured = {}

    class FakeDesk:
        def __init__(self, **kwargs):
            captured["init"] = kwargs
            self.state_file = tmp_path / "orb_state.json"

        def run_loop(self, **kwargs):
            captured["loop"] = kwargs

    monkeypatch.setattr(cli, "load_config", lambda: SimpleNamespace(telegram_bot_token="tok", telegram_chat_id="cid"))
    monkeypatch.setattr(cli, "get_kite_client", lambda **kw: object())
    monkeypatch.setattr(cli, "TelegramNotifier", lambda **kw: ("NOTIFIER", kw))
    monkeypatch.setattr(cli, "OrderManager", lambda **kw: None)
    monkeypatch.setattr(cli, "setup_logging", lambda **kw: None)
    monkeypatch.setattr(cli, "DirectionalOrbDesk", FakeDesk)

    assert cli.main(["--paper", "--no-telegram", "--log-dir", str(tmp_path)]) == 0
    assert captured["init"]["notifier"] is None

    assert cli.main(["--paper", "--log-dir", str(tmp_path)]) == 0
    assert captured["init"]["notifier"] == ("NOTIFIER", {"bot_token": "tok", "chat_id": "cid"})
