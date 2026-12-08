# High-Beta F&O Stock ORB 4-ITM Option Buying Desk Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a production-grade `stock_orb_buyer_desk` package that screens the Top 20 high-beta liquid NSE F&O stocks, applies the `orb-option-seller-desk` 09:20–09:30 ORB + TWAP/EMA/ADX/MTF-RSI signal rules, buys the 4-ITM monthly option (`CE` on `BULL`, `PE` on `BEAR`), and exits on `+50%` gain, `-10%` SL, daily max-loss cap, or `15:10` IST square-off.

**Architecture:** Decompose the desk into single-responsibility modules under `stock_orb_buyer_desk/` (`models.py`, `ports.py`, `formatter.py`, `contracts.py`, `signals.py`, `screener.py`, `engine.py`) with a thin CLI (`scripts/run_stock_orb_buyer_desk.py`) and Docker service (`stock-orb-buyer-desk`). Reuse `strategy/directional_orb_desk.py` (`compute_adx14`, `compute_mtf_rsi`), `strategy/order_manager.py`, `strategy/state_store.py`, `strategy/ledger.py`, `strategy/event_calendar.py`, and `strategy/holidays.py`, while generalizing `strategy/broker_utils.py` to support both long and short broker reconciliation cleanly.

**Tech Stack:** Python 3.12, `kiteconnect`, `pandas`, `numpy`, `pytest`, `ruff`, `mypy`, Docker Compose.

**Spec:** `docs/superpowers/specs/2026-12-08-stock-orb-option-buyer-desk-design.md`

## Global Constraints
- Python >= 3.10 (container uses Python 3.12); preserve existing comments/docstrings on untouched code.
- Follow `python-solid-architecture`: typed `@dataclass` models with `.from_dict()`/`.to_dict()` preserving `extra`, `typing.Protocol` ports, pure `html.escape` formatters, narrow internal exception catches, and `is_token_error()` propagation on all Kite calls.
- Signal parity with `strategy/orb_option_seller_desk.py`: 09:20–09:30 IST 2-bar opening range (ignore 09:15–09:20), completed 5m bars up to `15:00` IST with `5s` candle buffer, `EMA(9/21)`, expanding intraday `TWAP`, `ADX(14) >= 20`, `MTF RSI(5m/15m)`.
- Option buying direction: `BULL` -> `BUY CE` (`ATM - 4` strikes), `BEAR` -> `BUY PE` (`ATM + 4` strikes); max 1 trade per stock per day (no reversal); exits purely on `+50%` target, `-10%` SL, daily max-loss cap, or `15:10` IST EOD square-off.
- Verify with `uv run python -m ruff check .`, `uv run python -m mypy`, `uv run python -m pytest -q`, and `docker compose config -q`.

---

### Task 1: Shared Long/Short Broker Position Reconciliation

**Files:**
- Modify: `strategy/broker_utils.py:17-88`
- Test: `tests/test_broker_utils.py`

**Interfaces:**
- Produces in `strategy/broker_utils.py`:
  - `get_broker_net_position(kite: Any, symbol: str, side: str = "SHORT") -> Tuple[int, float]`
  - `get_broker_net_short(kite: Any, symbol: str) -> Tuple[int, float]`
  - `get_broker_net_long(kite: Any, symbol: str) -> Tuple[int, float]`
  - `reconcile_pre_exit_position(kite: Any, symbol: str, expected_qty: int, side: str = "SHORT", label: str = "") -> Tuple[bool, int]`
  - `reconcile_pre_exit_short(kite: Any, symbol: str, expected_qty: int, label: str = "") -> Tuple[bool, int]`
  - `reconcile_pre_exit_long(kite: Any, symbol: str, expected_qty: int, label: str = "") -> Tuple[bool, int]`

- [ ] **Step 1: Write failing tests for long/short broker reconciliation**

```python
# tests/test_broker_utils.py
from types import SimpleNamespace
import pytest
from strategy.broker_utils import (
    get_broker_net_long,
    get_broker_net_short,
    reconcile_pre_exit_long,
    reconcile_pre_exit_short,
)


def _mock_kite(net_rows):
    return SimpleNamespace(positions=lambda: {"net": net_rows})


def test_get_broker_net_long_returns_positive_qty_and_weighted_avg():
    kite = _mock_kite([
        {"tradingsymbol": "TATAMOTORS26DEC740CE", "quantity": 550, "average_price": 42.0},
        {"tradingsymbol": "TATAMOTORS26DEC740CE", "quantity": 550, "average_price": 46.0},
    ])
    qty, avg = get_broker_net_long(kite, "NFO:TATAMOTORS26DEC740CE")
    assert qty == 1100
    assert avg == pytest.approx(44.0)


def test_get_broker_net_long_returns_zero_when_flat_or_short():
    kite = _mock_kite([{"tradingsymbol": "TATAMOTORS26DEC740CE", "quantity": -550, "average_price": 42.0}])
    assert get_broker_net_long(kite, "NFO:TATAMOTORS26DEC740CE") == (0, 0.0)


def test_reconcile_pre_exit_long_handles_flat_partial_and_full():
    flat_kite = _mock_kite([])
    assert reconcile_pre_exit_long(flat_kite, "NFO:ABC", 550, label="BUYER") == (True, 0)

    partial_kite = _mock_kite([{"tradingsymbol": "ABC", "quantity": 275, "average_price": 10.0}])
    assert reconcile_pre_exit_long(partial_kite, "NFO:ABC", 550, label="BUYER") == (False, 275)

    full_kite = _mock_kite([{"tradingsymbol": "ABC", "quantity": 550, "average_price": 10.0}])
    assert reconcile_pre_exit_long(full_kite, "NFO:ABC", 550, label="BUYER") == (False, 550)


def test_short_wrappers_remain_unchanged():
    kite = _mock_kite([{"tradingsymbol": "NIFTY26DEC24000CE", "quantity": -65, "average_price": 120.0}])
    assert get_broker_net_short(kite, "NFO:NIFTY26DEC24000CE") == (65, 120.0)
    assert reconcile_pre_exit_short(kite, "NFO:NIFTY26DEC24000CE", 130) == (False, 65)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python -m pytest tests/test_broker_utils.py -v`
Expected: FAIL with `ImportError: cannot import name 'get_broker_net_long'`

- [ ] **Step 3: Implement unified side-aware helpers in `strategy/broker_utils.py`**

Replace `get_broker_net_short` / `reconcile_pre_exit_short` bodies with parameterized `get_broker_net_position` and `reconcile_pre_exit_position`, keeping `get_broker_net_short` and `reconcile_pre_exit_short` delegating to `side="SHORT"` and adding `get_broker_net_long` and `reconcile_pre_exit_long` delegating to `side="LONG"`:

```python
def get_broker_net_position(kite: Any, symbol: str, side: str = "SHORT") -> Tuple[int, float]:
    """
    Query net broker positions for `symbol` on the requested `side` ('SHORT' or 'LONG').
    Returns `(held_qty, avg_price)` where `held_qty > 0` when net on that side, else `(0, 0.0)`.
    """
    side_norm = side.upper()
    if side_norm not in ("SHORT", "LONG"):
        raise ValueError(f"Invalid side: {side!r}")
    tsym = strip_exchange_prefix(symbol)
    net_positions = kite.positions().get("net", [])
    total_qty = 0
    weighted_val = 0.0
    total_side_rows_qty = 0
    for pos in net_positions:
        if pos.get("tradingsymbol") == tsym:
            qty = int(pos.get("quantity") or 0)
            total_qty += qty
            matches_side = (qty < 0) if side_norm == "SHORT" else (qty > 0)
            if matches_side:
                abs_q = abs(qty)
                total_side_rows_qty += abs_q
                weighted_val += abs_q * float(pos.get("average_price") or 0.0)
    is_active = (total_qty < 0) if side_norm == "SHORT" else (total_qty > 0)
    if not is_active:
        return 0, 0.0
    avg_px = (weighted_val / total_side_rows_qty) if total_side_rows_qty > 0 else 0.0
    return abs(total_qty), avg_px


def get_broker_net_short(kite: Any, symbol: str) -> Tuple[int, float]:
    return get_broker_net_position(kite, symbol, side="SHORT")


def get_broker_net_long(kite: Any, symbol: str) -> Tuple[int, float]:
    return get_broker_net_position(kite, symbol, side="LONG")


def reconcile_pre_exit_position(
    kite: Any,
    symbol: str,
    expected_qty: int,
    side: str = "SHORT",
    label: str = "",
) -> Tuple[bool, int]:
    """Verify live net position before submitting an exit order on `side` ('SHORT' or 'LONG')."""
    side_norm = side.upper()
    if side_norm not in ("SHORT", "LONG"):
        raise ValueError(f"Invalid side: {side!r}")
    if kite is None or not hasattr(kite, "positions"):
        return False, expected_qty
    tsym = strip_exchange_prefix(symbol)
    prefix = f"{label}: " if label else ""
    try:
        net_positions = kite.positions().get("net", [])
        if isinstance(net_positions, list):
            broker_qty = sum(
                int(pos.get("quantity") or 0)
                for pos in net_positions
                if pos.get("tradingsymbol") == tsym
            )
            already_flat = (broker_qty >= 0) if side_norm == "SHORT" else (broker_qty <= 0)
            if already_flat:
                logger.warning(
                    "[LIVE] Pre-exit check: %s%s is already flat at broker (qty=%d); skipping exit order.",
                    prefix,
                    symbol,
                    broker_qty,
                )
                return True, 0
            held_qty = abs(broker_qty)
            if held_qty < expected_qty:
                logger.warning(
                    "[LIVE] Pre-exit check: %s%s broker %s qty (%d) < expected qty (%d); capping exit.",
                    prefix,
                    symbol,
                    side_norm.lower(),
                    held_qty,
                    expected_qty,
                )
                return False, held_qty
    except Exception as exc:
        if is_token_error(exc):
            raise
        logger.warning("[LIVE] Pre-exit broker check failed for %s (%s); proceeding with exit.", symbol, exc)
    return False, expected_qty


def reconcile_pre_exit_short(kite: Any, symbol: str, expected_qty: int, label: str = "") -> Tuple[bool, int]:
    return reconcile_pre_exit_position(kite, symbol, expected_qty, side="SHORT", label=label)


def reconcile_pre_exit_long(kite: Any, symbol: str, expected_qty: int, label: str = "") -> Tuple[bool, int]:
    return reconcile_pre_exit_position(kite, symbol, expected_qty, side="LONG", label=label)
```

- [ ] **Step 4: Run tests to verify pass**

Run: `uv run python -m pytest tests/test_broker_utils.py tests/test_orb_option_seller_desk.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add strategy/broker_utils.py tests/test_broker_utils.py
git commit -m "feat(broker): generalize long/short broker reconciliation helpers"
```

---

### Task 2: Domain Models, Ports & HTML Formatters

**Files:**
- Create: `stock_orb_buyer_desk/__init__.py`
- Create: `stock_orb_buyer_desk/models.py`
- Create: `stock_orb_buyer_desk/ports.py`
- Create: `stock_orb_buyer_desk/formatter.py`
- Test: `tests/test_stock_orb_buyer_models.py`

**Interfaces:**
- Produces in `stock_orb_buyer_desk/models.py`:
  - `StockOrbConfig` dataclass (`lots=1`, `max_concurrent=5`, `target_pct=0.50`, `sl_pct=0.10`, `skip_0_1_dte=False`, `max_loss_rs=0.0`, `entry_cutoff_time=time(15,0)`, `exit_cutoff_time=time(15,10)`, `use_trend_filters=True`, `min_adx=20.0`, `use_rsi_filter=True`, `order_type="LIMIT"`, `limit_buffer_pct=0.05`, `candle_buffer_sec=5`, `skip_event_days=True`, `top_n=20`, `min_turnover_cr=100.0`, `beta_lookback_days=60`, `universe_max_age_days=7`)
  - `StockUniverseEntry` (`.from_dict()`, `.to_dict()` preserving `extra`)
  - `UniverseSnapshot` (`.from_dict()`, `.to_dict()` preserving `extra`)
  - `StockPositionState` (`.from_dict()`, `.to_dict()`, `.empty(stock_symbol)` preserving `extra`)
  - `StockOrbDeskState` (`.from_dict()`, `.to_dict()`, `.empty(date_str, mode)` preserving `extra`)
- Produces in `stock_orb_buyer_desk/ports.py`:
  - `BrokerFeed` Protocol, `UniverseRepository` Protocol, `StockOrderPort` Protocol
- Produces in `stock_orb_buyer_desk/formatter.py`:
  - `format_universe_refreshed`, `format_stock_orb_skipped_event`, `format_stock_orb_entry`, `format_stock_orb_entry_failed`, `format_stock_orb_entry_unresolved`, `format_stock_orb_exit`, `format_stock_orb_partial_exit`, `format_stock_orb_already_flat`, `format_stock_orb_broker_reconciled`

- [ ] **Step 1: Write failing tests for models and HTML-escaped formatters**

```python
# tests/test_stock_orb_buyer_models.py
from stock_orb_buyer_desk.formatter import format_stock_orb_entry, format_stock_orb_exit
from stock_orb_buyer_desk.models import (
    StockOrbDeskState,
    StockPositionState,
    StockUniverseEntry,
    UniverseSnapshot,
)


def test_universe_snapshot_roundtrip_preserves_unknown_extra_keys():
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


def test_desk_state_roundtrip_preserves_positions_and_extra():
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


def test_formatters_escape_html_characters():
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
    exit_msg = format_stock_orb_exit("PAPER", "TARGET<50>", "NFO:M&M26DEC3000CE", 350, 150.0, 100.0, 17500.0)
    assert "TARGET&lt;50&gt;" in exit_msg
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python -m pytest tests/test_stock_orb_buyer_models.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'stock_orb_buyer_desk'`

- [ ] **Step 3: Create `models.py`, `ports.py`, `formatter.py`, and initial `__init__.py`**

Write `stock_orb_buyer_desk/models.py`, `stock_orb_buyer_desk/ports.py`, `stock_orb_buyer_desk/formatter.py`, and `stock_orb_buyer_desk/__init__.py` cleanly with full type annotations, lossless `.from_dict()`/`.to_dict()` `extra` preservation, `Protocol` definitions matching `OrderManager` (`buy(..., reason=..., tick_size=...)`, `sell(..., tick_size=...)`, `get_order_status`, `cancel_order`), and HTML-escaped Telegram message builders.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run python -m pytest tests/test_stock_orb_buyer_models.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add stock_orb_buyer_desk/__init__.py stock_orb_buyer_desk/models.py stock_orb_buyer_desk/ports.py stock_orb_buyer_desk/formatter.py tests/test_stock_orb_buyer_models.py
git commit -m "feat(stock-orb-buyer): add typed models, protocol ports, and HTML formatters"
```

---

### Task 3: Monthly Expiry & 4-ITM Option Contract Selector

**Files:**
- Create: `stock_orb_buyer_desk/contracts.py`
- Test: `tests/test_stock_orb_buyer_contracts.py`

**Interfaces:**
- Produces in `stock_orb_buyer_desk/contracts.py`:
  - `OptionContractSpec` frozen dataclass (`symbol: str`, `strike: float`, `expiry: date`, `lot_size: int`, `tick_size: float`)
  - `resolve_stock_monthly_expiry(instruments: Sequence[Mapping[str, Any]], underlying: str, today_date: date, skip_0_1_dte: bool = False) -> date`
  - `resolve_4itm_option_contract(instruments: Sequence[Mapping[str, Any]], underlying: str, spot: float, opt_type: str, today_date: Optional[date] = None, skip_0_1_dte: bool = False, itm_depth: int = 4) -> OptionContractSpec`

- [ ] **Step 1: Write failing tests for monthly expiry and 4-ITM strike selection**

```python
# tests/test_stock_orb_buyer_contracts.py
from datetime import date
import pytest
from stock_orb_buyer_desk.contracts import resolve_4itm_option_contract, resolve_stock_monthly_expiry


def _make_chain(underlying: str, expiry: str, strikes: list[float], lot_size: int = 550):
    rows = []
    for s in strikes:
        for opt in ("CE", "PE"):
            rows.append({
                "name": underlying,
                "instrument_type": opt,
                "expiry": expiry,
                "strike": s,
                "tradingsymbol": f"{underlying}26DEC{int(s)}{opt}",
                "lot_size": lot_size,
                "tick_size": 0.05,
            })
    return rows


def test_resolve_4itm_ce_and_pe_selects_four_steps_in_the_money():
    strikes = [700.0, 720.0, 740.0, 760.0, 780.0, 800.0, 820.0, 840.0, 860.0, 880.0, 900.0]
    instruments = _make_chain("TATAMOTORS", "2026-12-31", strikes, lot_size=550)

    ce = resolve_4itm_option_contract(instruments, "TATAMOTORS", spot=802.0, opt_type="CE", today_date=date(2026, 12, 8))
    assert ce.strike == 720.0  # ATM=800 -> 4 ITM CE = 720
    assert ce.symbol == "NFO:TATAMOTORS26DEC720CE"
    assert ce.lot_size == 550

    pe = resolve_4itm_option_contract(instruments, "TATAMOTORS", spot=802.0, opt_type="PE", today_date=date(2026, 12, 8))
    assert pe.strike == 880.0  # ATM=800 -> 4 ITM PE = 880
    assert pe.symbol == "NFO:TATAMOTORS26DEC880PE"


def test_resolve_monthly_expiry_skips_0_1_dte_when_enabled():
    instruments = (
        _make_chain("RELIANCE", "2026-12-31", [1200.0, 1250.0, 1300.0])
        + _make_chain("RELIANCE", "2027-01-28", [1200.0, 1250.0, 1300.0])
    )
    assert resolve_stock_monthly_expiry(instruments, "RELIANCE", date(2026, 12, 30), skip_0_1_dte=False) == date(2026, 12, 31)
    assert resolve_stock_monthly_expiry(instruments, "RELIANCE", date(2026, 12, 30), skip_0_1_dte=True) == date(2027, 1, 28)


def test_resolve_4itm_raises_when_insufficient_itm_strikes():
    instruments = _make_chain("HAL", "2026-12-31", [4000.0, 4100.0, 4200.0, 4300.0])
    with pytest.raises(ValueError, match="4-ITM"):
        resolve_4itm_option_contract(instruments, "HAL", spot=4100.0, opt_type="CE", today_date=date(2026, 12, 8))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python -m pytest tests/test_stock_orb_buyer_contracts.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'stock_orb_buyer_desk.contracts'`

- [ ] **Step 3: Implement `stock_orb_buyer_desk/contracts.py`**

Implement `OptionContractSpec`, `resolve_stock_monthly_expiry`, `has_itm_depth`, and `resolve_4itm_option_contract` using sorted unique strikes per `(underlying, opt_type, expiry)`, deterministic ATM index (`min` on `(abs(strike - spot), strike)`), and explicit `ValueError` when fewer than `itm_depth` ITM strikes exist.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run python -m pytest tests/test_stock_orb_buyer_contracts.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add stock_orb_buyer_desk/contracts.py tests/test_stock_orb_buyer_contracts.py
git commit -m "feat(stock-orb-buyer): add monthly expiry and 4-ITM option contract selector"
```

---

### Task 4: Per-Stock ORB Signal Evaluator

**Files:**
- Create: `stock_orb_buyer_desk/signals.py`
- Test: `tests/test_stock_orb_buyer_signals.py`

**Interfaces:**
- Consumes: `compute_adx14`, `compute_mtf_rsi` from `strategy.directional_orb_desk`
- Produces in `stock_orb_buyer_desk/signals.py`:
  - `to_ist_naive(dt: datetime) -> datetime`
  - `extract_opening_range(bars_df: pd.DataFrame, target_date: date, now_dt: datetime, range_start_time: time = time(9, 20), range_end_time: time = time(9, 30)) -> Optional[Tuple[float, float]]`
  - `evaluate_stock_orb_signal(bars_df: pd.DataFrame, target_date: Optional[date] = None, range_start_time: time = time(9, 20), range_end_time: time = time(9, 30), entry_cutoff_time: time = time(15, 0), use_trend_filters: bool = True, min_adx: float = 20.0, use_rsi_filter: bool = True, now_dt: Optional[datetime] = None, candle_buffer_sec: int = 5) -> Optional[Dict[str, Any]]`

- [ ] **Step 1: Write failing tests for signal parity (`BULL -> CE`, `BEAR -> PE`, 09:15 ignored, forming candle dropped)**

Write `tests/test_stock_orb_buyer_signals.py` constructing synthetic prior-day + intraday 5m OHLC DataFrames verifying:
1. Bullish breakout above `09:20–09:30` high (while `09:15` had an extreme spike that must be ignored) with `close > twap`, `ema9 > ema21`, `rsi5 > rsi15 and rsi5 > 50`, `adx14 >= 20` returns `direction="BULL"`, `opt_type="CE"`.
2. Bearish breakdown below `09:20–09:30` low returns `direction="BEAR"`, `opt_type="PE"`.
3. `now_dt` within `candle_buffer_sec` of bar start returns `None`, and forming bar is excluded.
4. ADX below `min_adx` suppresses signal.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python -m pytest tests/test_stock_orb_buyer_signals.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'stock_orb_buyer_desk.signals'`

- [ ] **Step 3: Implement `stock_orb_buyer_desk/signals.py`**

Implement `to_ist_naive`, `extract_opening_range`, and `evaluate_stock_orb_signal` mirroring `OrbOptionSellerDesk.evaluate_signal` exactly, except mapping `BULL -> "CE"` and `BEAR -> "PE"` for option buying!

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run python -m pytest tests/test_stock_orb_buyer_signals.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add stock_orb_buyer_desk/signals.py tests/test_stock_orb_buyer_signals.py
git commit -m "feat(stock-orb-buyer): add 09:20-09:30 ORB signal evaluator for option buying"
```

---

### Task 5: High-Beta Liquid F&O Stock Screener

**Files:**
- Create: `stock_orb_buyer_desk/screener.py`
- Test: `tests/test_stock_orb_buyer_screener.py`

**Interfaces:**
- Consumes: `StockUniverseEntry`, `UniverseSnapshot`, `StockOrbConfig` from `stock_orb_buyer_desk/models.py`; `has_itm_depth` from `stock_orb_buyer_desk/contracts.py`; `JsonStateStore` from `strategy.state_store`; `is_token_error` from `kite.client`
- Produces in `stock_orb_buyer_desk/screener.py`:
  - `compute_ols_beta(stock_closes: pd.Series, benchmark_closes: pd.Series, lookback_days: int = 60, min_overlap: int = 40) -> Optional[float]`
  - `YahooDailyFeed` (`.fetch_daily_bars(symbol, days)`)
  - `HighBetaScreener`:
    - `load_or_refresh(kite: Any, nfo_instruments: Optional[List[Dict[str, Any]]] = None, nse_instruments: Optional[List[Dict[str, Any]]] = None, force_refresh: bool = False, now_dt: Optional[datetime] = None) -> UniverseSnapshot`
    - `refresh(kite: Any, nfo_instruments: Optional[List[Dict[str, Any]]] = None, nse_instruments: Optional[List[Dict[str, Any]]] = None, now_dt: Optional[datetime] = None) -> UniverseSnapshot`

- [ ] **Step 1: Write failing tests for screener ranking, liquidity filter, index exclusion, overrides, and staleness**

Write `tests/test_stock_orb_buyer_screener.py` testing:
1. Index options (`NIFTY`, `BANKNIFTY`) are excluded because they are absent from `NSE` `EQ` instruments.
2. Illiquid stocks (`avg_turnover_cr < min_turnover_cr`) and stocks lacking 4-ITM strike depth are filtered out.
3. Remaining F&O stocks are ranked descending by 60-day OLS beta vs `NIFTY 50` and capped at `top_n`.
4. Existing `pinned` / `excluded` lists in `high_beta_fno_stocks.json` are respected across refreshes.
5. Stale snapshot (> `universe_max_age_days`) triggers refresh, while fresh snapshot reuses disk cache without calling `historical_data`.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python -m pytest tests/test_stock_orb_buyer_screener.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'stock_orb_buyer_desk.screener'`

- [ ] **Step 3: Implement `stock_orb_buyer_desk/screener.py`**

Implement `compute_ols_beta`, `YahooDailyFeed`, and `HighBetaScreener` with gentle pacing (`request_delay_sec=0.35` configurable to `0.0` in tests), strict `is_token_error` propagation, Yahoo `.NS` fallback when `kite` is `None` or offline mode requested, and atomic `JsonStateStore` persistence.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run python -m pytest tests/test_stock_orb_buyer_screener.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add stock_orb_buyer_desk/screener.py tests/test_stock_orb_buyer_screener.py
git commit -m "feat(stock-orb-buyer): add Top 20 high-beta liquid F&O stock screener"
```

---

### Task 6: Multi-Stock Execution, +50% Target / -10% SL & Reconciliation Engine

**Files:**
- Create: `stock_orb_buyer_desk/engine.py`
- Modify: `stock_orb_buyer_desk/__init__.py`
- Test: `tests/test_stock_orb_buyer_engine.py`

**Interfaces:**
- Consumes: `StockOrbConfig`, `StockOrbDeskState`, `StockPositionState`, `StockUniverseEntry`, `UniverseSnapshot` from `models.py`; `resolve_4itm_option_contract` from `contracts.py`; `evaluate_stock_orb_signal`, `extract_opening_range`, `to_ist_naive` from `signals.py`; `HighBetaScreener` from `screener.py`; `formatter.py`; `get_broker_net_long`, `reconcile_pre_exit_long` from `strategy.broker_utils`; `JsonStateStore` from `strategy.state_store`; `append_trade_ledger`, `observe_premium`, `record_exit_diagnostic` from `strategy.ledger`; `event_day_name` from `strategy.event_calendar`; `is_market_open` from `strategy.holidays`; `ensure_kite_session`, `is_token_error` from `kite.client`
- Produces in `stock_orb_buyer_desk/engine.py`:
  - `StockOrbBuyerDesk` (`step`, `run_loop`, `enter_position`, `exit_position`, `reconcile_positions`, `save_state`)

- [ ] **Step 1: Write failing tests covering entry, +50% target, -10% SL, EOD, concurrency, max-loss, partial fills, and reconciliation**

Write `tests/test_stock_orb_buyer_engine.py` covering:
1. `BULL` breakout buys 4-ITM `CE` via `OrderManager.buy`, sets `target_price = 1.50 * entry` and `sl_price = 0.90 * entry`.
2. `BEAR` breakout buys 4-ITM `PE` via `OrderManager.buy`.
3. Batched `kite.ltp(...)` hitting `>= 1.50 * entry` exits via `OrderManager.sell` with `TARGET_50_PCT`, sets `status="CLOSED"`, and never re-enters that stock same day.
4. Option premium dropping to `<= 0.90 * entry` exits via `OrderManager.sell` with `SL_10_PCT` (no reversal).
5. `now_dt >= 15:10` triggers `EOD_CUTOFF` across all open positions.
6. `max_concurrent` stops scanning/entering once open positions reach cap.
7. `max_loss_rs` exits all open positions with `MAX_LOSS_CAP` and halts entries for the day.
8. `ENTRY_PENDING` adopts filled broker long qty on next step, or resets to `IDLE` if broker flat.
9. `reconcile_pre_exit_long` skips duplicate sell order when broker is already flat (`*_BROKER_ALREADY_FLAT`).
10. Partial exit fills book partial P&L, leave `OPEN` with `exit_pending_reason`, and finish on next step.
11. `reconcile_positions` marks missing broker long positions `CLOSED` (`BROKER_RECONCILED`).
12. Token errors propagate out of `step` and trigger `session_refresher` in `run_loop`.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python -m pytest tests/test_stock_orb_buyer_engine.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'stock_orb_buyer_desk.engine'`

- [ ] **Step 3: Implement `stock_orb_buyer_desk/engine.py` and export from `__init__.py`**

Write `StockOrbBuyerDesk` cleanly (< ~500 lines, helper methods per concern: `_recover_pending_entries`, `_monitor_open_positions`, `_scan_for_entries`, `_verify_order_fill`, `_adopt_broker_long`, `_recover_exit_slice_fills`, `enter_position`, `exit_position`, `reconcile_positions`, `step`, `run_loop`).

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run python -m pytest tests/test_stock_orb_buyer_engine.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add stock_orb_buyer_desk/engine.py stock_orb_buyer_desk/__init__.py tests/test_stock_orb_buyer_engine.py
git commit -m "feat(stock-orb-buyer): implement multi-stock ORB 4-ITM buying engine and reconciliation"
```

---

### Task 7: CLI Runner, Docker Target, Docker Compose & Full Verification

**Files:**
- Create: `scripts/run_stock_orb_buyer_desk.py`
- Modify: `Dockerfile:45-75`
- Modify: `docker-compose.yml:55-115`
- Test: `tests/test_run_stock_orb_buyer_cli.py`

**Interfaces:**
- Produces in `scripts/run_stock_orb_buyer_desk.py`: `build_parser() -> argparse.ArgumentParser`, `main(args: Optional[Sequence[str]] = None) -> int`

- [ ] **Step 1: Write failing CLI tests**

Write `tests/test_run_stock_orb_buyer_cli.py` testing:
1. Default parser values (`--paper` default, `--lots=1`, `--max-concurrent=5`, `--target-pct=0.50`, `--sl-pct=0.10`, `--top-n=20`, `--min-adx=20.0`).
2. Invalid inputs rejected (`--lots 0`, `--max-concurrent 0`, `--target-pct 0`, `--sl-pct 1.0`, bad `--entry-cutoff`).
3. `--once --live` returns exit code `2` without trading.
4. `--show-universe` prints universe table from mocked/temp JSON and exits `0`.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python -m pytest tests/test_run_stock_orb_buyer_cli.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.run_stock_orb_buyer_desk'`

- [ ] **Step 3: Implement `scripts/run_stock_orb_buyer_desk.py`, update `Dockerfile` & `docker-compose.yml`**

- `Dockerfile`: Copy `stock_orb_buyer_desk/` and `scripts/run_stock_orb_buyer_desk.py` in `runtime-base` (or in `stock-orb-buyer` target) and add `FROM runtime AS stock-orb-buyer`.
- `docker-compose.yml`: Add `stock-orb-buyer-desk` service defaulting to `["--paper", "--lots", "1", "--max-concurrent", "5", "--target-pct", "0.50", "--sl-pct", "0.10", "--poll", "5", "--candle-buffer", "5", "--entry-cutoff", "15:00", "--exit-time", "15:10", "--min-adx", "20"]`.

- [ ] **Step 4: Run static checks, unit tests, and Docker Compose config check**

Run:
1. `uv run python -m ruff check .`
2. `uv run python -m mypy stock_orb_buyer_desk strategy/broker_utils.py scripts/run_stock_orb_buyer_desk.py`
3. `uv run python -m pytest -q` (with clean `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` env check too)
4. `docker compose config -q`

- [ ] **Step 5: Apply `trading-code-review` checklist and commit**

Review entry, fill verification, `ENTRY_PENDING` adoption, `LIMIT -> MARKET` exit escalation, partial exits, `reconcile_pre_exit_long`, and `reconcile_positions` against `.agents/skills/trading-code-review/SKILL.md`, fix any findings, re-run verification, and commit.
