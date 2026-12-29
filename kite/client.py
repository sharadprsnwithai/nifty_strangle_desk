import contextlib
import json
import logging
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from kiteconnect import KiteConnect
from kiteconnect.exceptions import TokenException
from config import load_config, KiteConfig
from kite.auth import login_with_totp

logger = logging.getLogger("kite.client")

LOCK_FILE = Path(__file__).resolve().parent.parent / "data" / ".kite_auth.lock"
SESSION_FILE = Path(__file__).resolve().parent.parent / "data" / "kite_session.json"
LOGIN_FAILURE_COOLDOWN_SECONDS = 30.0

SAFE_RETRY_METHODS = frozenset({
    "profile",
    "margins",
    "order_margins",
    "basket_order_margins",
    "orders",
    "order_history",
    "trades",
    "positions",
    "holdings",
    "historical_data",
    "quote",
    "ltp",
    "ohlc",
    "instruments",
    "mf_orders",
    "mf_holdings",
})

ORDER_METHODS = frozenset({
    "place_order",
    "modify_order",
    "cancel_order",
    "place_gtt",
    "modify_gtt",
    "delete_gtt",
})


@contextmanager
def interprocess_auth_lock(
    lock_path: Optional[Path] = None,
    timeout_seconds: float = 45.0,
    poll_seconds: float = 0.5,
    stale_seconds: float = 90.0,
):
    """
    Acquires an atomic inter-process file lock across Windows and Linux.
    Ensures that concurrent strategy processes (e.g. Strangle Desk, ORB Desk, Stock Swing)
    do not fight over TOTP login or overwrite tokens.
    """
    lock_path = lock_path or LOCK_FILE
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    fd = None

    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_RDWR)
            os.write(fd, f"pid={os.getpid()},time={time.time()}\n".encode("utf-8"))
            break
        except (FileExistsError, OSError):
            try:
                mtime = lock_path.stat().st_mtime
                if time.time() - mtime > stale_seconds:
                    try:
                        lock_path.unlink(missing_ok=True)
                        logger.warning("Removed stale authentication lock file (%s).", lock_path)
                    except OSError:
                        pass
            except OSError:
                pass

            if time.time() - start_time >= timeout_seconds:
                raise TimeoutError(
                    f"Timed out waiting {timeout_seconds:.1f}s for Kite auth lock ({lock_path})."
                ) from None
            time.sleep(poll_seconds)

    try:
        yield
    finally:
        if fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)
            with contextlib.suppress(OSError):
                lock_path.unlink(missing_ok=True)


def load_shared_session(session_path: Optional[Path] = None) -> Dict[str, Any]:
    """Reads the shared Kite session JSON from ./data/kite_session.json if present."""
    session_path = session_path or SESSION_FILE
    try:
        if not session_path.exists():
            return {}
        data = json.loads(session_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError, UnicodeDecodeError, ValueError):
        return {}


def save_shared_session(
    api_key: str,
    access_token: str,
    session_path: Optional[Path] = None,
    updated_by: Optional[str] = None,
) -> bool:
    """Atomically persists the active Kite access_token to ./data/kite_session.json."""
    session_path = session_path or SESSION_FILE
    try:
        session_path.parent.mkdir(parents=True, exist_ok=True)
        existing = load_shared_session(session_path)
        gen = int(existing.get("generation", 0) or 0) + 1
        payload = {
            "api_key": api_key,
            "access_token": access_token,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "updated_ts": time.time(),
            "updated_by": updated_by or f"pid={os.getpid()}",
            "generation": gen,
            "last_login_failure_ts": 0.0,
        }
        tmp_path = session_path.with_name(f".{session_path.name}.{os.getpid()}.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, session_path)
        return True
    except (OSError, TypeError, ValueError) as e:
        logger.warning("Failed to save shared Kite session (%s): %s", session_path, e)
        return False


def _record_login_failure(session_path: Optional[Path] = None) -> None:
    """Records a TOTP login failure timestamp so peer containers honor a short cooldown."""
    session_path = session_path or SESSION_FILE
    try:
        session_path.parent.mkdir(parents=True, exist_ok=True)
        existing = load_shared_session(session_path)
        existing["last_login_failure_ts"] = time.time()
        tmp_path = session_path.with_name(f".{session_path.name}.{os.getpid()}.tmp")
        tmp_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        os.replace(tmp_path, session_path)
    except (OSError, TypeError, ValueError):
        pass


def _validate_token(api_key: str, token: str) -> Optional[KiteConnect]:
    """Tests if a token is active and valid with Zerodha Kite without mutating caller state."""
    if not token:
        return None
    try:
        test_kite = KiteConnect(api_key=api_key)
        test_kite.set_access_token(token)
        profile = test_kite.profile()
        logger.info("Validated Kite access token for user %s (%s).", profile.get("user_name"), profile.get("user_id"))
        return test_kite
    except Exception:
        return None


class ManagedKiteClient:
    """
    Transparent wrapper around KiteConnect that keeps all running strategies
    synchronized on a single shared Kite session:
    - Before API calls, checks ./data/kite_session.json mtime and immediately
      rehydrates any newer access_token generated by a peer strategy.
    - On TokenException / auth failure:
      1. Acquires interprocess_auth_lock()
      2. Checks & rehydrates from ./data/kite_session.json (or .env) if a peer refreshed
      3. Otherwise regenerates via login_with_totp() once and persists to shared store
      4. Retries safe read-only calls once; for order-mutating calls, refreshes the
         session and re-raises so OrderManager handles order safety/reconciliation.
    """

    def __init__(
        self,
        kite: KiteConnect,
        api_key: str,
        access_token: Optional[str] = None,
        config: Optional[KiteConfig] = None,
        needs_validation: bool = False,
        session_path: Optional[Path] = None,
    ):
        self._kite = kite
        self._api_key = api_key
        self._current_token = access_token or getattr(kite, "access_token", None)
        self._config = config
        self._needs_validation = needs_validation
        self._session_path = session_path or SESSION_FILE
        self._session_mtime: Optional[float] = self._stat_session_mtime()
        self._refresh_lock = threading.RLock()

    def _stat_session_mtime(self) -> Optional[float]:
        try:
            return self._session_path.stat().st_mtime if self._session_path.exists() else None
        except OSError:
            return None

    def set_access_token(self, access_token: str) -> None:
        with self._refresh_lock:
            self._kite.set_access_token(access_token)
            self._current_token = access_token
            self._needs_validation = False

    def _sync_from_shared_session(self) -> bool:
        """Fast mtime check to adopt a newer token written by another strategy process."""
        mtime = self._stat_session_mtime()
        if mtime is None or mtime == self._session_mtime:
            return False

        with self._refresh_lock:
            mtime = self._stat_session_mtime()
            if mtime is None or mtime == self._session_mtime:
                return False
            self._session_mtime = mtime
            data = load_shared_session(self._session_path)
            shared_token = data.get("access_token")
            shared_api_key = data.get("api_key")
            if (
                shared_token
                and isinstance(shared_token, str)
                and (not shared_api_key or shared_api_key == self._api_key)
                and shared_token != self._current_token
            ):
                logger.info(
                    "[KITE] Rehydrated updated access_token from shared session (gen=%s).",
                    data.get("generation", "?"),
                )
                self._kite.set_access_token(shared_token)
                self._current_token = shared_token
                self._needs_validation = False
                return True
        return False

    def _recover_session(self, failed_token: Optional[str] = None) -> bool:
        """
        Check -> Rehydrate -> Regenerate under inter-process lock.
        Returns True if a fresh/valid token is now active on self._kite.
        """
        with self._refresh_lock:
            # Another thread in this process may have already refreshed while we waited
            if self._current_token and failed_token and self._current_token != failed_token:
                return True

            with interprocess_auth_lock():
                # 1. Check & Rehydrate from shared session file
                shared = load_shared_session(self._session_path)
                shared_token = shared.get("access_token")
                shared_api_key = shared.get("api_key")
                if (
                    shared_token
                    and isinstance(shared_token, str)
                    and (not shared_api_key or shared_api_key == self._api_key)
                    and shared_token != failed_token
                    and _validate_token(self._api_key, shared_token)
                ):
                    logger.info(
                        "[KITE] Rehydrated valid access_token from peer strategy (gen=%s).",
                        shared.get("generation", "?"),
                    )
                    self._kite.set_access_token(shared_token)
                    self._current_token = shared_token
                    self._session_mtime = self._stat_session_mtime()
                    self._needs_validation = False
                    return True

                # 2. Check & Rehydrate from .env fallback
                cfg = self._config or load_config()
                if (
                    cfg.access_token
                    and cfg.access_token != failed_token
                    and cfg.access_token != shared_token
                    and _validate_token(cfg.api_key, cfg.access_token)
                ):
                    logger.info("[KITE] Rehydrated valid access_token from .env.")
                    save_shared_session(cfg.api_key, cfg.access_token, session_path=self._session_path)
                    self._kite.set_access_token(cfg.access_token)
                    self._current_token = cfg.access_token
                    self._session_mtime = self._stat_session_mtime()
                    self._needs_validation = False
                    return True

                # 3. Cooldown check before regenerating via TOTP
                last_fail = float(shared.get("last_login_failure_ts", 0.0) or 0.0)
                if last_fail and (time.time() - last_fail) < LOGIN_FAILURE_COOLDOWN_SECONDS:
                    raise RuntimeError(
                        f"Kite TOTP login is in {LOGIN_FAILURE_COOLDOWN_SECONDS:.0f}s cooldown after a recent failure."
                    )

                # 4. Regenerate via automated TOTP login
                logger.warning("[KITE] Shared token invalid/expired; regenerating session via TOTP login...")
                new_token = login_with_totp(cfg)
                if not new_token:
                    _record_login_failure(self._session_path)
                    raise RuntimeError("Failed to authenticate with Zerodha Kite using TOTP. Check credentials in .env.")

                save_shared_session(cfg.api_key, new_token, session_path=self._session_path)
                self._kite.set_access_token(new_token)
                self._current_token = new_token
                self._session_mtime = self._stat_session_mtime()
                self._needs_validation = False
                return True

    def _invoke_safe(self, name: str, *args: Any, **kwargs: Any) -> Any:
        """Invoke a read-only KiteConnect method with shared session sync and single token recovery."""
        self._sync_from_shared_session()
        token_used = self._current_token
        try:
            return getattr(self._kite, name)(*args, **kwargs)
        except Exception as e:
            if not is_token_error(e):
                raise
            logger.warning("[KITE] Token error on %s(): %s. Recovering shared session...", name, e)
            self._recover_session(failed_token=token_used)
            return getattr(self._kite, name)(*args, **kwargs)

    # Explicit forwarding methods so runtime Protocol checks (PositionBook, QuoteFeed,
    # MarginEstimator) succeed cleanly under Python 3.12+ without __getattr__ bypasses.
    def ltp(self, *instruments: Any) -> Dict[str, Any]:
        return dict(self._invoke_safe("ltp", *instruments) or {})

    def quote(self, *instruments: Any) -> Dict[str, Any]:
        return dict(self._invoke_safe("quote", *instruments) or {})

    def ohlc(self, *instruments: Any) -> Dict[str, Any]:
        return dict(self._invoke_safe("ohlc", *instruments) or {})

    def historical_data(self, *args: Any, **kwargs: Any) -> Any:
        return self._invoke_safe("historical_data", *args, **kwargs)

    def instruments(self, exchange: Optional[str] = None) -> List[Dict[str, Any]]:
        res = self._invoke_safe("instruments", exchange) if exchange is not None else self._invoke_safe("instruments")
        return list(res or [])

    def positions(self) -> Dict[str, Any]:
        return dict(self._invoke_safe("positions") or {})

    def orders(self) -> List[Dict[str, Any]]:
        return list(self._invoke_safe("orders") or [])

    def order_history(self, order_id: Any) -> List[Dict[str, Any]]:
        return list(self._invoke_safe("order_history", order_id) or [])

    def trades(self) -> List[Dict[str, Any]]:
        return list(self._invoke_safe("trades") or [])

    def margins(self, segment: Optional[str] = None) -> Dict[str, Any]:
        res = self._invoke_safe("margins", segment) if segment is not None else self._invoke_safe("margins")
        return dict(res or {})

    def order_margins(self, params: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return list(self._invoke_safe("order_margins", params) or [])

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._kite, name)
        if not callable(attr):
            return attr

        if name in SAFE_RETRY_METHODS:
            def _safe_wrapped(*args: Any, **kwargs: Any) -> Any:
                return self._invoke_safe(name, *args, **kwargs)

            return _safe_wrapped

        if name in ORDER_METHODS:
            def _order_wrapped(*args: Any, **kwargs: Any) -> Any:
                self._sync_from_shared_session()
                token_used = self._current_token
                try:
                    return getattr(self._kite, name)(*args, **kwargs)
                except Exception as e:
                    if is_token_error(e):
                        logger.warning("[KITE] Token error on order call %s(): %s. Refreshing session before re-raising...", name, e)
                        try:
                            self._recover_session(failed_token=token_used)
                        except Exception as rec_err:
                            logger.error("[KITE] Session recovery after order token error failed: %s", rec_err)
                    raise

            return _order_wrapped

        return attr

    def __eq__(self, other: object) -> bool:
        if isinstance(other, ManagedKiteClient):
            return self._kite == other._kite
        return self._kite == other


def get_kite_client(
    config: Optional[KiteConfig] = None,
    force_login: bool = False,
    validate: Optional[bool] = None,
    check_market_hours: bool = False,
    ignore_holidays: bool = False,
) -> ManagedKiteClient:
    """
    Initializes and authenticates a KiteConnect client session wrapped in ManagedKiteClient.
    1. If check_market_hours=True and market is closed, loads cached access_token
       locally without making network API calls to kite.profile().
    2. If market is active (or check_market_hours=False), validates token using kite.profile().
    3. If force_login=True or token is missing/expired, executes automated TOTP login.
       Uses an inter-process lock and double-checked shared session validation to prevent
       concurrent strategy processes from conflicting or invalidating each other's tokens.
    """
    cfg = config or load_config()
    kite = KiteConnect(api_key=cfg.api_key)

    # Prefer shared session file if it matches api_key and config wasn't explicitly overridden
    token = cfg.access_token
    if config is None:
        shared = load_shared_session()
        if shared.get("api_key") == cfg.api_key and shared.get("access_token"):
            token = shared["access_token"]

    market_reason = "Market hours check disabled"
    if check_market_hours:
        from strategy.holidays import is_market_open, is_premarket_window
        market_open, market_reason = is_market_open(ignore_holidays=ignore_holidays)
        is_pre = is_premarket_window(ignore_holidays=ignore_holidays)
        should_validate = validate if validate is not None else (market_open or is_pre or ignore_holidays)
    else:
        should_validate = validate if validate is not None else True

    if not force_login and token:
        kite.set_access_token(token)
        if not should_validate:
            logger.info("[KITE] Market is closed (%s). Loaded cached access token locally without API call.", market_reason)
            return ManagedKiteClient(kite, api_key=cfg.api_key, access_token=token, config=config, needs_validation=True)

        try:
            logger.info("Validating cached Kite access token...")
            profile = kite.profile()
            logger.info(f"Connected to Kite as {profile.get('user_name', cfg.user_id)} ({profile.get('user_id')})")
            if config is None:
                save_shared_session(cfg.api_key, token)
            return ManagedKiteClient(kite, api_key=cfg.api_key, access_token=token, config=config, needs_validation=False)
        except TokenException:
            logger.warning("Cached access token has expired or is invalid. Initiating fresh TOTP login...")
        except Exception as e:
            logger.warning("Validation failed (%s). Proceeding to re-authenticate...", e)

    if not should_validate and not force_login:
        logger.info("[KITE] Market is closed (%s). Deferring TOTP login until market open / pre-market session.", market_reason)
        return ManagedKiteClient(kite, api_key=cfg.api_key, access_token=token, config=config, needs_validation=True)

    with interprocess_auth_lock():
        # Double-checked locking: check shared session file and .env for peer refresh
        if config is None:
            shared = load_shared_session()
            shared_token = shared.get("access_token") if shared.get("api_key") == cfg.api_key else None
            if shared_token and shared_token != token:
                logger.info("Detected fresh access token in shared session from a peer strategy. Validating...")
                test_client = _validate_token(cfg.api_key, shared_token)
                if test_client:
                    logger.info("Shared access token validated successfully. Reusing session without redundant login.")
                    return ManagedKiteClient(test_client, api_key=cfg.api_key, access_token=shared_token, config=config, needs_validation=False)

            reloaded_cfg = load_config()
            reloaded_token = reloaded_cfg.access_token
            if reloaded_token and reloaded_token != token:
                logger.info("Detected fresh access token written to .env by a peer strategy process. Validating...")
                test_client = _validate_token(reloaded_cfg.api_key, reloaded_token)
                if test_client:
                    logger.info("Shared access token from .env validated successfully. Reusing session without redundant login.")
                    save_shared_session(reloaded_cfg.api_key, reloaded_token)
                    return ManagedKiteClient(test_client, api_key=reloaded_cfg.api_key, access_token=reloaded_token, config=config, needs_validation=False)
            cfg = reloaded_cfg

        logger.info("Logging in with TOTP 2FA...")
        new_token = login_with_totp(cfg)
        if not new_token:
            _record_login_failure()
            raise RuntimeError("Failed to authenticate with Zerodha Kite using TOTP. Check credentials in .env.")

        if config is None:
            save_shared_session(cfg.api_key, new_token)
        kite.set_access_token(new_token)
        try:
            profile = kite.profile()
            logger.info(f"Successfully authenticated as {profile.get('user_name', cfg.user_id)} ({profile.get('user_id')})")
        except Exception as e:
            logger.warning("Could not fetch profile after fresh TOTP authentication (%s), but access token is set.", e)
        return ManagedKiteClient(kite, api_key=cfg.api_key, access_token=new_token, config=config, needs_validation=False)


def is_token_error(e: Exception) -> bool:
    """
    Detects whether an exception specifically indicates an expired, revoked,
    or invalid Zerodha Kite Connect session access token (as opposed to an
    instrument_token error, rate limit, or transient network issue).
    """
    if isinstance(e, TokenException) or "tokenexception" in type(e).__name__.lower():
        return True

    err_str = str(e).lower()
    if "instrument_token" in err_str or "instrument token" in err_str:
        return False
    if "too many requests" in err_str or "429" in err_str:
        return False

    return (
        "incorrect `api_key`" in err_str
        or "incorrect api_key" in err_str
        or ("access_token" in err_str and ("invalid" in err_str or "expired" in err_str or "missing" in err_str or "incorrect" in err_str))
        or "token is invalid" in err_str
        or "token expired" in err_str
        or "session expired" in err_str
        or "invalid token" in err_str
        or "user not logged in" in err_str
        or ("403" in err_str and "forbidden" in err_str)
    )


def ensure_kite_session(
    kite: Optional[Any] = None,
    force_login: bool = False,
    check_market_hours: bool = False,
    ignore_holidays: bool = False,
) -> Any:
    """
    Validates active KiteConnect session by verifying connectivity with kite.profile().
    If expired, invalid, or force_login=True:
    1. First checks if ./data/kite_session.json or .env already has a fresh, valid token
       generated by another strategy. If so, adopts that token without logging in.
    2. If still expired/missing, acquires an inter-process lock and performs automated TOTP
       login, safely updating shared session + .env and returning the authenticated session.
    """
    if check_market_hours and not force_login:
        from strategy.holidays import is_market_open, is_premarket_window
        market_open, market_reason = is_market_open(ignore_holidays=ignore_holidays)
        is_pre = is_premarket_window(ignore_holidays=ignore_holidays)
        if not (market_open or is_pre or ignore_holidays):
            logger.info("[KITE] Market is closed (%s). Skipping session profile check.", market_reason)
            return kite

    if isinstance(kite, ManagedKiteClient) and not force_login:
        try:
            kite.profile()
            return kite
        except Exception as e:
            err_str = str(e).lower()
            if "too many requests" in err_str or "429" in err_str:
                logger.warning("Kite API rate limit encountered during profile check (%s). Preserving existing token.", e)
                return kite
            if "read timed out" in err_str or "connection" in err_str or "timeout" in err_str or "502" in err_str or "503" in err_str or "504" in err_str:
                logger.warning("Transient network/server error during Kite profile check (%s). Preserving existing session.", e)
                return kite
            if not is_token_error(e):
                logger.warning("Kite profile check encountered unexpected non-auth error (%s). Preserving existing session.", e)
                return kite
            kite._recover_session(failed_token=kite._current_token)
            return kite

    if kite is not None and not force_login:
        try:
            kite.profile()
            return kite
        except Exception as e:
            err_str = str(e).lower()
            if "too many requests" in err_str or "429" in err_str:
                logger.warning("Kite API rate limit encountered during profile check (%s). Preserving existing token.", e)
                return kite
            if "read timed out" in err_str or "connection" in err_str or "timeout" in err_str or "502" in err_str or "503" in err_str or "504" in err_str:
                logger.warning("Transient network/server error during Kite profile check (%s). Preserving existing session.", e)
                return kite
            if not is_token_error(e):
                logger.warning("Kite profile check encountered unexpected non-auth error (%s). Preserving existing session.", e)
                return kite
            logger.warning("Kite session token is expired or invalidated (%s). Refreshing...", e)

    # Check shared session file and .env for a fresh token from a peer strategy
    current_token = getattr(kite, "access_token", None) if kite else None
    if kite is None or current_token is None or isinstance(current_token, str):
        cfg = load_config()
        shared = load_shared_session()
        shared_token = shared.get("access_token") if shared.get("api_key") == cfg.api_key else None
        candidate_token = shared_token or cfg.access_token
        if candidate_token and isinstance(candidate_token, str) and candidate_token != current_token:
            logger.info("Found updated access token from a peer strategy. Testing validity before logging in...")
            test_client = _validate_token(cfg.api_key, candidate_token)
            if test_client:
                logger.info("Shared token is valid (shared across strategies). Reusing session without new login.")
                if kite is not None and hasattr(kite, "set_access_token"):
                    with contextlib.suppress(Exception):
                        kite.set_access_token(candidate_token)
                    return kite
                return ManagedKiteClient(test_client, api_key=cfg.api_key, access_token=candidate_token)

    logger.info("Acquiring fresh Kite session via automated TOTP login...")
    new_client = get_kite_client(force_login=True)
    if kite is not None and hasattr(new_client, "access_token") and hasattr(kite, "set_access_token"):
        with contextlib.suppress(Exception):
            kite.set_access_token(new_client.access_token)
    return new_client
