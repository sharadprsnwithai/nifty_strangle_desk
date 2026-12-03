from unittest.mock import MagicMock, patch
import pytest
from kiteconnect.exceptions import TokenException
from config import KiteConfig
from kite.client import get_kite_client

@pytest.fixture(autouse=True)
def isolate_shared_session_files(tmp_path, monkeypatch):
    monkeypatch.setattr("kite.client.SESSION_FILE", tmp_path / "kite_session.json")
    monkeypatch.setattr("kite.client.LOCK_FILE", tmp_path / ".kite_auth.lock")


@pytest.fixture
def mock_config():
    return KiteConfig(
        api_key="mock_api_key",
        api_secret="mock_secret",
        user_id="mock_user",
        password="mock_password",
        totp_key="JBSWY3DPEHPK3PXP",
        access_token="valid_cached_token"
    )

def test_get_kite_client_cached_token_valid(mock_config):
    with patch("kite.client.KiteConnect") as MockKite:
        mock_instance = MagicMock()
        mock_instance.profile.return_value = {"user_id": "mock_user"}
        MockKite.return_value = mock_instance
        
        client = get_kite_client(config=mock_config, force_login=False)
        assert client == mock_instance
        mock_instance.set_access_token.assert_called_with("valid_cached_token")
        mock_instance.profile.assert_called_once()

def test_get_kite_client_cached_token_expired_triggers_login(mock_config):
    with patch("kite.client.KiteConnect") as MockKite, \
         patch("kite.client.login_with_totp") as mock_login:
        
        mock_instance = MagicMock()
        # First call to profile raises TokenException, second call after login succeeds
        mock_instance.profile.side_effect = [TokenException("Token is invalid"), {"user_id": "mock_user"}]
        MockKite.return_value = mock_instance
        mock_login.return_value = "newly_generated_token"
        
        client = get_kite_client(config=mock_config, force_login=False)
        assert client == mock_instance
        mock_login.assert_called_once()
        mock_instance.set_access_token.assert_called_with("newly_generated_token")

def test_get_kite_client_force_login(mock_config):
    with patch("kite.client.KiteConnect") as MockKite, \
         patch("kite.client.login_with_totp") as mock_login:
        
        mock_instance = MagicMock()
        mock_instance.profile.return_value = {"user_id": "mock_user"}
        MockKite.return_value = mock_instance
        mock_login.return_value = "forced_token_123"
        
        client = get_kite_client(config=mock_config, force_login=True)
        assert client == mock_instance
        mock_login.assert_called_once()
        mock_instance.set_access_token.assert_called_with("forced_token_123")

def test_get_kite_client_no_cached_token_triggers_login():
    config_no_token = KiteConfig(
        api_key="mock_api_key",
        api_secret="mock_secret",
        user_id="mock_user",
        password="mock_password",
        totp_key="JBSWY3DPEHPK3PXP",
        access_token=None
    )
    with patch("kite.client.KiteConnect") as MockKite, \
         patch("kite.client.login_with_totp") as mock_login:
        mock_instance = MagicMock()
        mock_instance.profile.return_value = {"user_id": "mock_user"}
        MockKite.return_value = mock_instance
        mock_login.return_value = "fresh_token_456"
        
        client = get_kite_client(config=config_no_token)
        assert client == mock_instance
        mock_login.assert_called_once_with(config_no_token)
        mock_instance.set_access_token.assert_called_once_with("fresh_token_456")

def test_get_kite_client_login_failure_raises_runtime_error(mock_config):
    with patch("kite.client.KiteConnect") as MockKite, \
         patch("kite.client.login_with_totp") as mock_login:
        mock_instance = MagicMock()
        mock_instance.profile.side_effect = TokenException("Token expired")
        MockKite.return_value = mock_instance
        mock_login.return_value = None
        
        with pytest.raises(RuntimeError, match="Failed to authenticate with Zerodha Kite using TOTP"):
            get_kite_client(config=mock_config, force_login=False)

def test_get_kite_client_default_config_loads_from_load_config(mock_config):
    with patch("kite.client.load_config", return_value=mock_config) as mock_load_config, \
         patch("kite.client.KiteConnect") as MockKite:
        mock_instance = MagicMock()
        mock_instance.profile.return_value = {"user_id": "mock_user"}
        MockKite.return_value = mock_instance
        
        client = get_kite_client()
        mock_load_config.assert_called_once()
        assert client == mock_instance


def test_ensure_kite_session_reuses_env_token_from_peer_strategy():
    from kite.client import ensure_kite_session
    old_kite = MagicMock()
    old_kite.access_token = "old_expired_token"
    old_kite.profile.side_effect = Exception("Incorrect `api_key` or `access_token`.")

    cfg_with_new_token = KiteConfig(
        api_key="mock_api_key",
        api_secret="mock_secret",
        user_id="mock_user",
        password="mock_password",
        totp_key="JBSWY3DPEHPK3PXP",
        access_token="new_valid_token_from_other_strategy"
    )

    valid_peer_client = MagicMock()
    valid_peer_client.profile.return_value = {"user_id": "mock_user"}

    with patch("kite.client.load_config", return_value=cfg_with_new_token), \
         patch("kite.client._validate_token", return_value=valid_peer_client), \
         patch("kite.client.get_kite_client") as mock_get_client:

        ensure_kite_session(kite=old_kite, force_login=False)
        assert old_kite.set_access_token.called
        old_kite.set_access_token.assert_called_with("new_valid_token_from_other_strategy")
        mock_get_client.assert_not_called()


def test_get_kite_client_market_closed_skips_api_validation(mock_config):
    with patch("kite.client.KiteConnect") as MockKite, \
         patch("strategy.holidays.is_market_open", return_value=(False, "Market closed today (Weekend)")), \
         patch("strategy.holidays.is_premarket_window", return_value=False):
        mock_instance = MagicMock()
        MockKite.return_value = mock_instance

        client = get_kite_client(config=mock_config, check_market_hours=True)
        assert client == mock_instance
        mock_instance.set_access_token.assert_called_with("valid_cached_token")
        mock_instance.profile.assert_not_called()


def test_get_kite_client_market_open_validates_profile(mock_config):
    with patch("kite.client.KiteConnect") as MockKite, \
         patch("strategy.holidays.is_market_open", return_value=(True, "Market OPEN")), \
         patch("strategy.holidays.is_premarket_window", return_value=False):
        mock_instance = MagicMock()
        mock_instance.profile.return_value = {"user_id": "mock_user"}
        MockKite.return_value = mock_instance

        client = get_kite_client(config=mock_config, check_market_hours=True)
        assert client == mock_instance
        mock_instance.profile.assert_called_once()


def test_ensure_kite_session_market_closed_skips_profile():
    from kite.client import ensure_kite_session
    mock_kite = MagicMock()
    with patch("strategy.holidays.is_market_open", return_value=(False, "Market closed")), \
         patch("strategy.holidays.is_premarket_window", return_value=False):
        res = ensure_kite_session(kite=mock_kite, force_login=False, check_market_hours=True)
        assert res == mock_kite
        mock_kite.profile.assert_not_called()


def test_ensure_kite_session_adopts_env_token_even_when_current_token_empty():
    from kite.client import ensure_kite_session
    mock_kite = MagicMock()
    mock_kite.access_token = None
    mock_kite.profile.side_effect = Exception("Incorrect `api_key` or `access_token`.")
    cfg_with_new_token = KiteConfig(
        api_key="mock_api_key",
        api_secret="mock_secret",
        user_id="mock_user",
        password="mock_password",
        totp_key="JBSWY3DPEHPK3PXP",
        access_token="peer_fresh_token"
    )
    valid_peer_client = MagicMock()
    with patch("kite.client.load_config", return_value=cfg_with_new_token), \
         patch("kite.client._validate_token", return_value=valid_peer_client), \
         patch("kite.client.get_kite_client") as mock_get_client:
        res = ensure_kite_session(kite=mock_kite, force_login=False)
        assert res is mock_kite
        mock_kite.set_access_token.assert_called_once_with("peer_fresh_token")
        mock_get_client.assert_not_called()


def test_managed_client_pre_call_rehydrates_from_shared_session(mock_config):
    from kite.client import ManagedKiteClient, save_shared_session
    raw_kite = MagicMock()
    raw_kite.access_token = "old_token"
    raw_kite.historical_data.return_value = [{"close": 24000.0}]

    client = ManagedKiteClient(raw_kite, api_key=mock_config.api_key, access_token="old_token", config=mock_config)
    save_shared_session(mock_config.api_key, "fresh_peer_token", updated_by="strangle-desk")

    with patch("kite.client.login_with_totp") as mock_login:
        bars = client.historical_data(256265, None, None, "5minute")
        assert bars == [{"close": 24000.0}]
        raw_kite.set_access_token.assert_called_with("fresh_peer_token")
        mock_login.assert_not_called()


def test_managed_client_simultaneous_failure_3_strategies_logs_in_once(mock_config):
    from concurrent.futures import ThreadPoolExecutor
    from kite.client import ManagedKiteClient

    def make_raw_kite():
        rk = MagicMock()
        rk.access_token = "expired_token"
        def set_tok(t):
            rk.access_token = t
        rk.set_access_token.side_effect = set_tok
        def hist(*args, **kwargs):
            if rk.access_token != "brand_new_token":
                raise TokenException("Incorrect `api_key` or `access_token`.")
            return [{"close": 24100.0}]
        rk.historical_data.side_effect = hist
        return rk

    clients = [
        ManagedKiteClient(make_raw_kite(), api_key=mock_config.api_key, access_token="expired_token", config=mock_config)
        for _ in range(3)
    ]

    with patch("kite.client.login_with_totp", return_value="brand_new_token") as mock_login, \
         patch("kite.client._validate_token", side_effect=lambda api_key, tok: MagicMock() if tok == "brand_new_token" else None):
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(lambda c: c.historical_data(256265, None, None, "5minute"), clients))

    assert all(r == [{"close": 24100.0}] for r in results)
    assert mock_login.call_count == 1
    assert all(c._current_token == "brand_new_token" for c in clients)


def test_managed_client_order_method_refreshes_but_does_not_blindly_retry(mock_config):
    from kite.client import ManagedKiteClient
    raw_kite = MagicMock()
    raw_kite.access_token = "expired_token"
    raw_kite.place_order.side_effect = TokenException("Incorrect `api_key` or `access_token`.")

    client = ManagedKiteClient(raw_kite, api_key=mock_config.api_key, access_token="expired_token", config=mock_config)
    with patch("kite.client.login_with_totp", return_value="fresh_token") as mock_login:
        with pytest.raises(TokenException):
            client.place_order(variety="regular", exchange="NFO", tradingsymbol="NIFTY26DEC24000CE",
                               transaction_type="SELL", quantity=75, product="MIS", order_type="MARKET")
        mock_login.assert_called_once()
        raw_kite.place_order.assert_called_once()
        raw_kite.set_access_token.assert_called_with("fresh_token")


def test_managed_client_login_failure_enforces_cooldown(mock_config):
    from kite.client import ManagedKiteClient
    raw_kite = MagicMock()
    raw_kite.access_token = "expired_token"
    raw_kite.quote.side_effect = TokenException("Token expired")

    client = ManagedKiteClient(raw_kite, api_key=mock_config.api_key, access_token="expired_token", config=mock_config)
    with patch("kite.client.login_with_totp", return_value=None) as mock_login:
        with pytest.raises(RuntimeError, match="Failed to authenticate"):
            client.quote(["NSE:NIFTY 50"])
        with pytest.raises(RuntimeError, match="cooldown"):
            client.quote(["NSE:NIFTY 50"])
        assert mock_login.call_count == 1


def test_nifty_regime_recovers_from_premarket_stale_token(mock_config, tmp_path):
    from datetime import datetime
    from strategy.nifty_regime import NiftyRegimeClassifier, IST

    raw_kite = MagicMock()
    raw_kite.access_token = "stale_yesterday_token"
    def set_tok(t):
        raw_kite.access_token = t
    raw_kite.set_access_token.side_effect = set_tok
    def hist(*args, **kwargs):
        if raw_kite.access_token != "fresh_0945_token":
            raise TokenException("Incorrect `api_key` or `access_token`.")
        return [
            {"date": datetime(2026, 12, 1, 9, 15, tzinfo=IST), "open": 24000, "high": 24050, "low": 23980, "close": 24030, "volume": 1000},
            {"date": datetime(2026, 12, 1, 9, 20, tzinfo=IST), "open": 24030, "high": 24080, "low": 24020, "close": 24070, "volume": 1000},
            {"date": datetime(2026, 12, 1, 9, 25, tzinfo=IST), "open": 24070, "high": 24100, "low": 24060, "close": 24090, "volume": 1000},
        ]
    raw_kite.historical_data.side_effect = hist
    raw_kite.quote.return_value = {"NSE:INDIA VIX": {"last_price": 14.5}}

    with patch("kite.client.KiteConnect", return_value=raw_kite), \
         patch("strategy.holidays.is_market_open", return_value=(False, "Pre-market")), \
         patch("strategy.holidays.is_premarket_window", return_value=False):
        client = get_kite_client(config=mock_config, check_market_hours=True)

    classifier = NiftyRegimeClassifier(
        state_file=tmp_path / "nifty_regime.json",
        log_file=tmp_path / "nifty_regime_log.csv",
    )
    now_dt = datetime(2026, 12, 1, 9, 45, 5, tzinfo=IST)
    with patch("kite.client.login_with_totp", return_value="fresh_0945_token") as mock_login:
        decision = classifier.evaluate_0945(client, now_dt=now_dt)

    mock_login.assert_called_once()
    assert decision.source == "OPENING_RANGE_V1"
    assert raw_kite.historical_data.call_count == 2
    assert raw_kite.quote.called


def test_interprocess_auth_lock_raises_on_timeout(tmp_path):
    from kite.client import interprocess_auth_lock

    lock_file = tmp_path / ".kite_auth.lock"
    lock_file.write_text("pid=99999,time=0\n", encoding="utf-8")

    entered = False
    with pytest.raises(TimeoutError, match="Timed out waiting for lock"):
        with interprocess_auth_lock(
            lock_path=lock_file,
            timeout_seconds=0.05,
            poll_seconds=0.01,
            stale_seconds=60.0,
        ):
            entered = True

    assert entered is False

