# MCX GOLDM Final-10-DTE Credit Spreads Desk Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify a `GOLDM`-only, `2`-lot, `NRML` positional credit-spread paper trading desk (`strategy/mcx_spreads/` + `scripts/run_mcx_goldm_spread_desk.py`) with atomic JSON persistence via `JsonStateStore`, pure signal/strike calculation, live Kite MCX quote/instrument integration, and Telegram/CSV reporting.

**Architecture:** The desk separates domain specs (`specs.py`), lossless JSON-serializable state/config models (`models.py`), pure `EMA(20)` / `4–10 DTE` / `1%–4%` strike selection logic (`signals.py`), Protocol-decoupled `NRML` spread sequencing (`executor.py`), and the polling/reconciliation state machine (`desk.py`), while reusing `strategy/state_store.py` (`JsonStateStore`), `strategy/order_manager.py` (`OrderManager`), `strategy/ledger.py` (`append_trade_ledger`), and `notifications/formatters.py` (pure HTML formatting).

**Tech Stack:** Python 3.12 (`uv`), `pandas`, `numpy`, `kiteconnect`, `pytest`, `ruff`, `mypy`.

**Spec:** [2026-12-10-mcx-final-10dte-credit-spreads-design.md](file:///d:/code/sharads_intraday_option_selling_desk/docs/superpowers/specs/2026-12-10-mcx-final-10dte-credit-spreads-design.md)

## Global Constraints

- **Scope & Defaults:** `GOLDM` only, `2` lots (`lots=2`), `PAPER` mode by default, `NRML` product, `data/mcx_goldm_spread_state.json` for atomic JSON persistence via `JsonStateStore`.
- **Verified Kite MCX Contract Semantics:** Kite `instruments("MCX")` uses `lot_size = 1` (order quantity sent to Kite equals `lots = 2`), `tick_size = 0.50`, `strike_step = 500.0`, while rupee P&L and MCX CTT/turnover scale by `contract_multiplier = 10` (`100g` per lot vs per-10g price quote).
- **Underlying Futures Linkage:** Resolve active `GOLDM` option expiry (`min(opt_expiry)` with `4 <= dte <= 10`, or currently open spread's `opt_expiry`), and resolve the underlying futures contract as the earliest `GOLDM` `FUT` with `fut_expiry >= opt_expiry` (e.g. `GOLDM27JANFUT` for `2026-12-29` options).
- **Entry Gates (`>= 18:00 IST`):** `0` open spreads, `4 <= (opt_expiry - today).days <= 10`, `EMA(20)` trend + slope agreement (`Spot > EMA20 and EMA20 > prev_EMA20` for Bull Put; opposite for Bear Call), liquidity check (`0 < bid < ask`, `(ask - bid) / mid <= 0.015`, `oi >= 100`), minimum credit (`credit >= max(10.0, 0.05 * wing_width)`).
- **Exits (First Trigger Wins):** `TP_50` (`spread_buyback <= 0.50 * entry_credit`), `SL_100` (`spread_buyback >= 2.00 * entry_credit`), or `EXPIRY_T_MINUS_1` (`>= 18:00 IST` when `(opt_expiry - today).days <= 1`, or anytime on expiry day).
- **SOLID & Quality Standards:** Adhere to `python-solid-architecture` — Protocol ports (`QuoteFeed`, `PositionBook`, `OrderExecutionPort` with `buy`), lossless `.from_dict()`/`.to_dict()` preserving unknown `extra` keys, parameterized PE/CE helpers (zero mirrored branches), narrow exception tuples internally, `html.escape` only in `notifications/formatters.py`, and pass `ruff check`, `mypy`, and `pytest -q` (`0` errors) at every task.

---

## File Structure Map

| File | Responsibility |
| :--- | :--- |
| `strategy/protocols.py` | Add `buy(...)` signature to `OrderExecutionPort` so Protocol callers can open protective wings without concrete `OrderManager` imports |
| `strategy/mcx_spreads/__init__.py` | Package exports for the MCX spread desk |
| `strategy/mcx_spreads/specs.py` | `@dataclass(frozen=True)` `McxSpreadInstrumentSpec` (`GOLDM`, `SILVERM`) with `contract_multiplier`, `strike_step`, `tick_size`, and MCX fee calculator |
| `strategy/mcx_spreads/models.py` | Lossless `@dataclass` `McxSpreadConfig` and `SpreadPositionState` (`.from_dict()` / `.to_dict()` preserving `extra` keys) |
| `strategy/mcx_spreads/signals.py` | Pure functions: MCX session clock, contract lookup (`opt_expiry`, `fut_expiry >= opt_expiry`), `EMA(20)` trend check, `1%–4%` strike solver, liquidity & credit gates |
| `strategy/mcx_spreads/executor.py` | Hedge-first entry / short-first exit `NRML` spread executor with `tick=0.50` marketable limits, paper fill price simulation (`bid`/`ask`), and partial-fill rollback |
| `strategy/mcx_spreads/desk.py` | `McxGoldmSpreadDesk` orchestrator: `JsonStateStore` atomic persistence (`data/mcx_goldm_spread_state.json`), entry/exit polling, position reconciliation, `append_trade_ledger`, Telegram hooks |
| `notifications/formatters.py` | Pure HTML Telegram formatters (`format_mcx_spread_entry`, `format_mcx_spread_exit`, `format_mcx_spread_error`) using `html.escape` |
| `scripts/run_mcx_goldm_spread_desk.py` | CLI runner defaulting to `--paper --lots 2 --symbol GOLDM --poll 60` (`--once` supported) |
| `tests/test_mcx_spreads_*.py` | Focused unit & integration tests per component |

---

### Task 1: Specs, Lossless JSON State Models & `OrderExecutionPort.buy`

**Files:**
- Modify: `strategy/protocols.py:25-56`
- Create: `strategy/mcx_spreads/__init__.py`
- Create: `strategy/mcx_spreads/specs.py`
- Create: `strategy/mcx_spreads/models.py`
- Test: `tests/test_mcx_spreads_models.py`

**Interfaces:**
- Modifies (`strategy/protocols.py`): adds `buy(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]: ...` to `OrderExecutionPort`.
- Produces (`strategy/mcx_spreads/specs.py`):
  - `McxSpreadInstrumentSpec(name: str, exchange: str, contract_multiplier: int, strike_step: float, tick_size: float, default_lots: int)`
  - `MCX_SPREAD_SPECS: Dict[str, McxSpreadInstrumentSpec]`
  - `get_mcx_spread_spec(symbol: str) -> McxSpreadInstrumentSpec`
  - `compute_mcx_spread_leg_charges(side: str, fill_price: float, multiplier: int, lots: int) -> Dict[str, float]`
- Produces (`strategy/mcx_spreads/models.py`):
  - `McxSpreadConfig` (`symbol="GOLDM"`, `lots=2`, `mode="PAPER"`, `product="NRML"`, `dte_min=4`, `dte_max=10`, `entry_time_ist="18:00"`, `tp_pct=0.50`, `sl_mult=2.0`, `max_spread_pct=0.015`, `min_oi=100`, `min_credit_width_ratio=0.05`, `min_credit_abs=10.0`, `poll_interval_sec=60`, `state_file="data/mcx_goldm_spread_state.json"`, `extra: Dict[str, Any]`)
  - `SpreadPositionState` (`status: str` in `IDLE | ENTERING_HEDGE | ENTERING_SHORT | OPEN | EXITING_SHORT | EXITING_LONG`, `symbol`, `direction`, `opt_type`, `opt_expiry`, `fut_symbol`, `short_tsym`, `long_tsym`, `short_strike`, `long_strike`, `lots`, `contract_multiplier`, `short_entry_price`, `long_entry_price`, `entry_credit`, `entry_fee`, `entry_time`, `long_order_id`, `short_order_id`, `last_spot`, `last_spread_buyback`, `closed_trades: List[Dict[str, Any]]`, `extra: Dict[str, Any]`)

- [x] **Step 1: Write the failing test**

```python
# tests/test_mcx_spreads_models.py
import pytest

from strategy.mcx_spreads.models import McxSpreadConfig, SpreadPositionState
from strategy.mcx_spreads.specs import compute_mcx_spread_leg_charges, get_mcx_spread_spec
from strategy.protocols import OrderExecutionPort
from strategy.order_manager import OrderManager


def test_order_manager_satisfies_order_execution_port_with_buy() -> None:
    om = OrderManager(mode="PAPER", product="NRML")
    assert isinstance(om, OrderExecutionPort)


def test_goldm_spec_and_charges() -> None:
    spec = get_mcx_spread_spec("GOLDM")
    assert spec.contract_multiplier == 10
    assert spec.strike_step == 500.0
    assert spec.tick_size == 0.50

    sell_chg = compute_mcx_spread_leg_charges("SELL", 3000.0, multiplier=10, lots=2)
    buy_chg = compute_mcx_spread_leg_charges("BUY", 1650.0, multiplier=10, lots=2)
    assert sell_chg["turnover"] == 60000.0
    assert sell_chg["ctt"] == 30.0
    assert buy_chg["ctt"] == 0.0
    assert buy_chg["stamp"] > 0.0

    with pytest.raises(ValueError):
        get_mcx_spread_spec("UNKNOWN_COMMODITY")


def test_models_roundtrip_preserves_extra_keys() -> None:
    cfg = McxSpreadConfig.from_dict({"lots": 2, "symbol": "GOLDM", "custom_flag": "abc"})
    assert cfg.lots == 2
    assert cfg.to_dict()["custom_flag"] == "abc"

    state = SpreadPositionState.from_dict({"status": "OPEN", "short_tsym": "MCX:GOLDM26DEC128000PE", "legacy_note": 42})
    assert state.status == "OPEN"
    d = state.to_dict()
    assert d["short_tsym"] == "MCX:GOLDM26DEC128000PE"
    assert d["legacy_note"] == 42
```

- [x] **Step 2: Run test to verify it fails**

Run: `uv run python -m pytest tests/test_mcx_spreads_models.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'strategy.mcx_spreads'`

- [x] **Step 3: Update `strategy/protocols.py` and implement `specs.py` and `models.py`**

Add `buy(...)` to `OrderExecutionPort` in `strategy/protocols.py`:
```python
    def buy(
        self,
        symbol: str,
        quantity: int,
        price: float,
        *args: Any,
        **kwargs: Any,
    ) -> Dict[str, Any]: ...
```

Implement `strategy/mcx_spreads/__init__.py`, `strategy/mcx_spreads/specs.py` (frozen dataclass specs + exact MCX fee function), and `strategy/mcx_spreads/models.py` (lossless `.from_dict()`/`.to_dict()` narrowing optional keys cleanly).

- [x] **Step 4: Run tests and static gates**

Run: `uv run python -m pytest tests/test_mcx_spreads_models.py -v && uv run python -m ruff check strategy/protocols.py strategy/mcx_spreads tests/test_mcx_spreads_models.py && uv run python -m mypy strategy/protocols.py strategy/mcx_spreads tests/test_mcx_spreads_models.py`
Expected: PASS (`3 passed`, `0` ruff errors, `0` mypy errors)

- [x] **Step 5: Commit**

```bash
git add strategy/protocols.py strategy/mcx_spreads/__init__.py strategy/mcx_spreads/specs.py strategy/mcx_spreads/models.py tests/test_mcx_spreads_models.py
git commit -m "feat(mcx-spreads): add specs, lossless state models, and buy port"
```

---

### Task 2: Pure MCX Signals, Contract Resolver, Trend & Strike Solver

**Files:**
- Create: `strategy/mcx_spreads/signals.py`
- Test: `tests/test_mcx_spreads_signals.py`

**Interfaces:**
- Consumes: `McxSpreadInstrumentSpec` (`specs.py`), `McxSpreadConfig` (`models.py`), `QuoteFeed` (`strategy/protocols.py`).
- Produces (`strategy/mcx_spreads/signals.py`):
  - `@dataclass(frozen=True) class McxContractPair`: `opt_expiry: date`, `fut_symbol: str`, `fut_expiry: date`, `fut_token: int`
  - `@dataclass(frozen=True) class SpreadCandidate`: `direction: str` (`BULL` | `BEAR`), `opt_type: str` (`PE` | `CE`), `short_tsym: str`, `long_tsym: str`, `short_strike: float`, `long_strike: float`, `short_bid: float`, `short_ask: float`, `long_bid: float`, `long_ask: float`, `expected_credit: float`, `spot: float`, `ema20: float`, `prev_ema20: float`, `dte_cal: int`
  - `is_mcx_session_open(now_ist: datetime, ignore_holidays: bool = False) -> Tuple[bool, str]`
  - `resolve_goldm_contracts(instruments: List[Dict[str, Any]], symbol: str, today: date, dte_min: int = 4, dte_max: int = 10) -> Optional[McxContractPair]`
  - `compute_ema20_signal(daily_closes: Sequence[float], live_spot: float) -> Tuple[Optional[str], float, float]`
  - `solve_credit_spread_strikes(spot: float, opt_type: str, strike_step: float) -> Tuple[float, float]` *(parameterized for `"PE"` and `"CE"` via `sign = -1` / `+1`)*
  - `validate_spread_liquidity(short_quote: Dict[str, Any], long_quote: Dict[str, Any], max_spread_pct: float, min_oi: int, wing_width: float, min_credit_width_ratio: float, min_credit_abs: float) -> Tuple[bool, str, float]`

- [x] **Step 1: Write the failing test**

```python
# tests/test_mcx_spreads_signals.py
from datetime import date, datetime

from strategy.mcx_spreads.signals import (
    compute_ema20_signal,
    is_mcx_session_open,
    resolve_goldm_contracts,
    solve_credit_spread_strikes,
    validate_spread_liquidity,
)


def test_solve_credit_spread_strikes_both_directions() -> None:
    short_pe, long_pe = solve_credit_spread_strikes(129056.0, "PE", strike_step=500.0)
    assert (short_pe, long_pe) == (128000.0, 124000.0)

    short_ce, long_ce = solve_credit_spread_strikes(129056.0, "CE", strike_step=500.0)
    assert (short_ce, long_ce) == (130500.0, 134000.0)


def test_compute_ema20_signal_bull_bear_and_flat() -> None:
    rising = [120000.0 + i * 200.0 for i in range(30)]
    sig_b, ema_now, ema_prev = compute_ema20_signal(rising, live_spot=127000.0)
    assert sig_b == "BULL"
    assert ema_now > ema_prev

    falling = [130000.0 - i * 200.0 for i in range(30)]
    sig_s, _, _ = compute_ema20_signal(falling, live_spot=123000.0)
    assert sig_s == "BEAR"

    # Price below rising EMA -> disagreed -> None
    sig_flat, _, _ = compute_ema20_signal(rising, live_spot=115000.0)
    assert sig_flat is None


def test_resolve_goldm_contracts_picks_next_fut_gte_opt_expiry() -> None:
    instruments = [
        {"name": "GOLDM", "instrument_type": "CE", "expiry": date(2026, 12, 29), "tradingsymbol": "GOLDM26DEC129000CE", "strike": 129000.0, "instrument_token": 1},
        {"name": "GOLDM", "instrument_type": "FUT", "expiry": date(2026, 12, 5), "tradingsymbol": "GOLDM26DECFUT", "strike": 0.0, "instrument_token": 2},
        {"name": "GOLDM", "instrument_type": "FUT", "expiry": date(2027, 1, 5), "tradingsymbol": "GOLDM27JANFUT", "strike": 0.0, "instrument_token": 3},
    ]
    pair = resolve_goldm_contracts(instruments, "GOLDM", today=date(2026, 12, 21), dte_min=4, dte_max=10)
    assert pair is not None
    assert pair.opt_expiry == date(2026, 12, 29)
    assert pair.fut_symbol == "MCX:GOLDM27JANFUT"
    assert pair.fut_expiry == date(2027, 1, 5)

    # Outside 4-10 DTE window -> None
    assert resolve_goldm_contracts(instruments, "GOLDM", today=date(2026, 12, 10), dte_min=4, dte_max=10) is None


def test_validate_spread_liquidity_checks_spread_oi_and_credit() -> None:
    good_short = {"oi": 2000, "depth": {"buy": [{"price": 2988.5}], "sell": [{"price": 2996.0}]}}
    good_long = {"oi": 1800, "depth": {"buy": [{"price": 1648.5}], "sell": [{"price": 1654.0}]}}
    ok, _, credit = validate_spread_liquidity(good_short, good_long, max_spread_pct=0.015, min_oi=100, wing_width=4000.0, min_credit_width_ratio=0.05, min_credit_abs=10.0)
    assert ok is True
    assert credit == 2988.5 - 1654.0

    thin_long = {"oi": 20, "depth": {"buy": [{"price": 1600.0}], "sell": [{"price": 1700.0}]}}
    ok2, reason2, _ = validate_spread_liquidity(good_short, thin_long, 0.015, 100, 4000.0, 0.05, 10.0)
    assert ok2 is False
    assert "OI" in reason2 or "spread" in reason2.lower()


def test_is_mcx_session_open_hours_and_weekends() -> None:
    assert is_mcx_session_open(datetime(2026, 12, 10, 18, 30))[0] is True
    assert is_mcx_session_open(datetime(2026, 12, 10, 8, 30))[0] is False
    assert is_mcx_session_open(datetime(2026, 12, 12, 18, 30))[0] is False  # Saturday
```

- [x] **Step 2: Run test to verify it fails**

Run: `uv run python -m pytest tests/test_mcx_spreads_signals.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'strategy.mcx_spreads.signals'`

- [x] **Step 3: Implement `strategy/mcx_spreads/signals.py`**

Implement clean, side-effect-free functions matching the interfaces above. Use a single unified strike solver:
```python
sign = -1.0 if opt_type_u == "PE" else 1.0
short_k = round((spot * (1.0 + sign * 0.01)) / strike_step) * strike_step
long_k = round((spot * (1.0 + sign * 0.04)) / strike_step) * strike_step
if (opt_type_u == "PE" and long_k >= short_k) or (opt_type_u == "CE" and long_k <= short_k):
    long_k = short_k + sign * strike_step
```

- [x] **Step 4: Run tests and static gates**

Run: `uv run python -m pytest tests/test_mcx_spreads_signals.py -v && uv run python -m ruff check strategy/mcx_spreads/signals.py tests/test_mcx_spreads_signals.py && uv run python -m mypy strategy/mcx_spreads/signals.py tests/test_mcx_spreads_signals.py`
Expected: PASS (`5 passed`, `0` ruff errors, `0` mypy errors)

- [x] **Step 5: Commit**

```bash
git add strategy/mcx_spreads/signals.py tests/test_mcx_spreads_signals.py
git commit -m "feat(mcx-spreads): add pure contract, EMA20, strike, and liquidity signals"
```

---

### Task 3: Margin-Safe Spread Executor (`NRML`, Hedge-First Entry / Short-First Exit)

**Files:**
- Create: `strategy/mcx_spreads/executor.py`
- Test: `tests/test_mcx_spreads_executor.py`

**Interfaces:**
- Consumes: `OrderExecutionPort` (`strategy/protocols.py`), `SpreadCandidate` (`signals.py`), `McxSpreadInstrumentSpec` (`specs.py`), `SpreadPositionState` (`models.py`), `JsonStateStore` (`strategy/state_store.py`).
- Produces (`strategy/mcx_spreads/executor.py`):
  - `@dataclass(frozen=True) class ExecutionResult`: `ok: bool`, `short_fill: float`, `long_fill: float`, `long_order_id: str`, `short_order_id: str`, `error: Optional[str] = None`
  - `class McxSpreadExecutor`:
    - `__init__(self, order_manager: OrderExecutionPort, spec: McxSpreadInstrumentSpec, state_store: JsonStateStore, product: str = "NRML", fill_timeout_sec: float = 10.0)`
    - `enter_spread(self, state: SpreadPositionState, candidate: SpreadCandidate, lots: int) -> ExecutionResult` *(buys long wing at `long_ask`, persists `ENTERING_HEDGE` -> `ENTERING_SHORT`, sells short leg at `short_bid`; rolls back long wing if short leg fails)*
    - `exit_spread(self, state: SpreadPositionState, short_ask: float, long_bid: float, reason: str) -> ExecutionResult` *(buys back short leg at `short_ask`, persists `EXITING_SHORT` -> `EXITING_LONG`, sells long wing at `long_bid`)*

- [x] **Step 1: Write the failing test**

```python
# tests/test_mcx_spreads_executor.py
from pathlib import Path

from strategy.mcx_spreads.executor import McxSpreadExecutor
from strategy.mcx_spreads.models import SpreadPositionState
from strategy.mcx_spreads.signals import SpreadCandidate
from strategy.mcx_spreads.specs import get_mcx_spread_spec
from strategy.order_manager import OrderManager
from strategy.state_store import JsonStateStore


def _sample_candidate() -> SpreadCandidate:
    return SpreadCandidate(
        direction="BULL",
        opt_type="PE",
        short_tsym="MCX:GOLDM26DEC128000PE",
        long_tsym="MCX:GOLDM26DEC124000PE",
        short_strike=128000.0,
        long_strike=124000.0,
        short_bid=2988.5,
        short_ask=2996.0,
        long_bid=1648.5,
        long_ask=1654.0,
        expected_credit=1334.5,
        spot=129056.0,
        ema20=127500.0,
        prev_ema20=127200.0,
        dte_cal=8,
    )


def test_executor_paper_entry_and_exit_sequencing(tmp_path: Path) -> None:
    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    om = OrderManager(mode="PAPER", product="NRML")
    ex = McxSpreadExecutor(om, get_mcx_spread_spec("GOLDM"), store)
    state = SpreadPositionState()

    ent = ex.enter_spread(state, _sample_candidate(), lots=2)
    assert ent.ok is True
    assert ent.long_fill == 1654.0
    assert ent.short_fill == 2988.5
    assert state.status == "OPEN"
    assert state.entry_credit == 1334.5

    ext = ex.exit_spread(state, short_ask=1400.0, long_bid=750.0, reason="TP_50")
    assert ext.ok is True
    assert ext.short_fill == 1400.0
    assert ext.long_fill == 750.0
    assert state.status == "IDLE"


def test_executor_rolls_back_long_wing_if_short_sell_fails(tmp_path: Path) -> None:
    class FailingShortOM(OrderManager):
        def sell(self, *args, **kwargs):
            raise RuntimeError("Margin shortfall")

    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    om = FailingShortOM(mode="PAPER", product="NRML")
    ex = McxSpreadExecutor(om, get_mcx_spread_spec("GOLDM"), store)
    state = SpreadPositionState()

    ent = ex.enter_spread(state, _sample_candidate(), lots=2)
    assert ent.ok is False
    assert "Margin shortfall" in (ent.error or "")
    assert state.status == "IDLE"
```

- [x] **Step 2: Run test to verify it fails**

Run: `uv run python -m pytest tests/test_mcx_spreads_executor.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'strategy.mcx_spreads.executor'`

- [x] **Step 3: Implement `strategy/mcx_spreads/executor.py`**

Implement `McxSpreadExecutor` using `OrderExecutionPort`, passing `tick_size=self.spec.tick_size` (`0.50`), `product=self.product` (`"NRML"`), `quantity=lots`, saving transitional states (`ENTERING_HEDGE`, `ENTERING_SHORT`, `EXITING_SHORT`, `EXITING_LONG`) atomically to `JsonStateStore`, polling `get_order_status` until `COMPLETE`, and reversing the long leg via `sell(...)` if short entry fails.

- [x] **Step 4: Run tests and static gates**

Run: `uv run python -m pytest tests/test_mcx_spreads_executor.py -v && uv run python -m ruff check strategy/mcx_spreads/executor.py tests/test_mcx_spreads_executor.py && uv run python -m mypy strategy/mcx_spreads/executor.py tests/test_mcx_spreads_executor.py`
Expected: PASS (`2 passed`, `0` ruff errors, `0` mypy errors)

- [x] **Step 5: Commit**

```bash
git add strategy/mcx_spreads/executor.py tests/test_mcx_spreads_executor.py
git commit -m "feat(mcx-spreads): add hedge-first/short-first NRML spread executor"
```

---

### Task 4: Telegram HTML Formatters & `McxGoldmSpreadDesk` State Machine

**Files:**
- Modify: `notifications/formatters.py` (append MCX spread formatters)
- Create: `strategy/mcx_spreads/desk.py`
- Test: `tests/test_mcx_spreads_desk.py`

**Interfaces:**
- Produces (`notifications/formatters.py`):
  - `format_mcx_spread_entry(mode: str, symbol: str, direction: str, short_tsym: str, long_tsym: str, lots: int, credit: float, spot: float, ema20: float, dte_cal: int) -> str`
  - `format_mcx_spread_exit(mode: str, symbol: str, reason: str, short_tsym: str, long_tsym: str, entry_credit: float, exit_spread: float, net_pnl: float, costs: float) -> str`
  - `format_mcx_spread_error(err_msg: str) -> str`
- Produces (`strategy/mcx_spreads/desk.py`):
  - `class McxGoldmSpreadDesk`:
    - `__init__(self, kite: QuoteFeed, order_manager: OrderExecutionPort, config: Optional[McxSpreadConfig] = None, notifier: Optional[Any] = None, state_store: Optional[JsonStateStore] = None, session_refresher: Optional[SessionRefresher] = None, ledger_path: Optional[Path] = None)`
    - `load_state(self) -> None`
    - `save_state(self) -> bool`
    - `step(self, now_ist: Optional[datetime] = None) -> Dict[str, Any]` *(handles: session guard, exit checks `TP_50` / `SL_100` / `EXPIRY_T_MINUS_1` with live option quotes, daily entry check `>= 18:00 IST` with `EMA(20)` + `4–10 DTE` + liquidity gate, atomic JSON persistence via `JsonStateStore` to `data/mcx_goldm_spread_state.json`, CSV append via `append_trade_ledger`, LIVE position reconciliation)*

- [x] **Step 1: Write the failing test**

```python
# tests/test_mcx_spreads_desk.py
from datetime import date, datetime, timedelta
from pathlib import Path

from strategy.mcx_spreads.desk import McxGoldmSpreadDesk
from strategy.mcx_spreads.models import McxSpreadConfig
from strategy.order_manager import OrderManager


class FakeKite:
    def __init__(self, fut_ltp: float = 129056.0, short_bid: float = 2988.5, short_ask: float = 2996.0, long_bid: float = 1648.5, long_ask: float = 1654.0) -> None:
        self.fut_ltp = fut_ltp
        self.short_bid = short_bid
        self.short_ask = short_ask
        self.long_bid = long_bid
        self.long_ask = long_ask

    def instruments(self, exchange=None):
        return [
            {"name": "GOLDM", "instrument_type": "PE", "expiry": date(2026, 12, 29), "tradingsymbol": "GOLDM26DEC128000PE", "strike": 128000.0, "instrument_token": 101},
            {"name": "GOLDM", "instrument_type": "PE", "expiry": date(2026, 12, 29), "tradingsymbol": "GOLDM26DEC124000PE", "strike": 124000.0, "instrument_token": 102},
            {"name": "GOLDM", "instrument_type": "FUT", "expiry": date(2027, 1, 5), "tradingsymbol": "GOLDM27JANFUT", "strike": 0.0, "instrument_token": 201},
        ]

    def historical_data(self, token, from_dt, to_dt, interval):
        return [{"date": date(2026, 11, 1) + timedelta(days=i), "close": 122000.0 + i * 200.0} for i in range(40)]

    def ltp(self, *syms):
        return {"MCX:GOLDM27JANFUT": {"last_price": self.fut_ltp}}

    def quote(self, syms):
        return {
            "MCX:GOLDM27JANFUT": {"last_price": self.fut_ltp, "oi": 5000, "depth": {"buy": [{"price": self.fut_ltp - 5}], "sell": [{"price": self.fut_ltp + 5}]}},
            "MCX:GOLDM26DEC128000PE": {"last_price": 0.5 * (self.short_bid + self.short_ask), "oi": 2400, "depth": {"buy": [{"price": self.short_bid}], "sell": [{"price": self.short_ask}]}},
            "MCX:GOLDM26DEC124000PE": {"last_price": 0.5 * (self.long_bid + self.long_ask), "oi": 2100, "depth": {"buy": [{"price": self.long_bid}], "sell": [{"price": self.long_ask}]}},
        }

    def positions(self):
        return {"net": [], "day": []}


def test_desk_paper_entry_json_persistence_and_tp50_exit(tmp_path: Path) -> None:
    state_path = tmp_path / "mcx_goldm_spread_state.json"
    ledger_path = tmp_path / "ledger.csv"
    cfg = McxSpreadConfig(symbol="GOLDM", lots=2, mode="PAPER", state_file=str(state_path))
    kite = FakeKite()
    desk = McxGoldmSpreadDesk(kite=kite, order_manager=OrderManager("PAPER", product="NRML"), config=cfg, ledger_path=ledger_path)

    # Dec 21, 2026 at 18:05 IST -> 8 DTE to Dec 29, bullish -> enters GOLDM 2-lot Bull Put Spread
    res1 = desk.step(now_ist=datetime(2026, 12, 21, 18, 5))
    assert res1["action"] == "ENTERED"
    assert state_path.exists()

    # Reload from JSON in a fresh desk instance to prove crash-recovery persistence
    desk2 = McxGoldmSpreadDesk(kite=kite, order_manager=OrderManager("PAPER", product="NRML"), config=cfg, ledger_path=ledger_path)
    assert desk2.state.status == "OPEN"
    assert desk2.state.lots == 2

    # Dec 24, 2026 at 14:00 IST -> spread decays to <= 50% of entry credit -> TP_50 exit
    kite.short_bid, kite.short_ask = 980.0, 990.0
    kite.long_bid, kite.long_ask = 450.0, 460.0
    res2 = desk2.step(now_ist=datetime(2026, 12, 24, 14, 0))
    assert res2["action"] == "EXITED"
    assert res2["reason"] == "TP_50"
    assert res2["net_pnl"] > 0
    assert desk2.state.status == "IDLE"
    assert len(desk2.state.closed_trades) == 1
    assert ledger_path.exists()
```

- [x] **Step 2: Run test to verify it fails**

Run: `uv run python -m pytest tests/test_mcx_spreads_desk.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'strategy.mcx_spreads.desk'`

- [x] **Step 3: Implement `notifications/formatters.py` helpers and `strategy/mcx_spreads/desk.py`**

Implement pure `html.escape`-safe formatters in `notifications/formatters.py` and `McxGoldmSpreadDesk` in `strategy/mcx_spreads/desk.py`:
- Persist state to `JsonStateStore(config.state_file)` after every state transition and periodic MTM update.
- Record completed spreads in `state.closed_trades` inside `data/mcx_goldm_spread_state.json` **and** via `append_trade_ledger(..., ledger_path=self.ledger_path)`.
- Compute net P&L using `contract_multiplier` (`10` for `GOLDM`) minus exact `compute_mcx_spread_leg_charges` across all 4 leg executions.
- Narrow error handling: propagate auth/token errors (`is_token_error`), catch explicit tuples `(OSError, ValueError, KeyError, TypeError)` internally, and isolate external Kite/Telegram network calls.

- [x] **Step 4: Run tests and static gates**

Run: `uv run python -m pytest tests/test_mcx_spreads_desk.py -v && uv run python -m ruff check notifications/formatters.py strategy/mcx_spreads/desk.py tests/test_mcx_spreads_desk.py && uv run python -m mypy notifications/formatters.py strategy/mcx_spreads/desk.py tests/test_mcx_spreads_desk.py`
Expected: PASS (`1 passed`, `0` ruff errors, `0` mypy errors)

- [x] **Step 5: Commit**

```bash
git add notifications/formatters.py strategy/mcx_spreads/desk.py tests/test_mcx_spreads_desk.py
git commit -m "feat(mcx-spreads): implement GOLDM credit spread desk with JSON persistence"
```

---

### Task 5: CLI Runner Script & End-to-End Verification

**Files:**
- Create: `scripts/run_mcx_goldm_spread_desk.py`
- Test: `tests/test_mcx_spreads_cli.py`

**Interfaces:**
- Consumes: `McxGoldmSpreadDesk` (`strategy/mcx_spreads/desk.py`), `McxSpreadConfig` (`strategy/mcx_spreads/models.py`), `load_config` (`config.py`), `get_kite_client` (`kite`), `TelegramNotifier` (`notifications/telegram.py`), `setup_logging` (`strategy/logger.py`), `OrderManager` (`strategy/order_manager.py`).
- Produces (`scripts/run_mcx_goldm_spread_desk.py`):
  - `build_parser() -> argparse.ArgumentParser`
  - `main(args: Optional[Sequence[str]] = None) -> int` *(defaults: `--paper`, `--symbol GOLDM`, `--lots 2`, `--poll 60`, `--state-file data/mcx_goldm_spread_state.json`)*

- [x] **Step 1: Write the failing test**

```python
# tests/test_mcx_spreads_cli.py
from pathlib import Path
from unittest.mock import MagicMock, patch

from scripts.run_mcx_goldm_spread_desk import build_parser, main


def test_cli_defaults_to_paper_goldm_2lots() -> None:
    ns = build_parser().parse_args([])
    assert ns.live is False
    assert ns.symbol == "GOLDM"
    assert ns.lots == 2
    assert ns.poll == 60
    assert ns.state_file == "data/mcx_goldm_spread_state.json"


def test_cli_once_paper_invokes_desk_step(tmp_path: Path) -> None:
    fake_desk = MagicMock()
    fake_desk.step.return_value = {"action": "IDLE"}
    with patch("scripts.run_mcx_goldm_spread_desk.load_config"), \
         patch("scripts.run_mcx_goldm_spread_desk.get_kite_client", return_value=MagicMock()), \
         patch("scripts.run_mcx_goldm_spread_desk.McxGoldmSpreadDesk", return_value=fake_desk):
        rc = main(["--paper", "--once", "--state-file", str(tmp_path / "state.json")])
    assert rc == 0
    fake_desk.step.assert_called_once()
```

- [x] **Step 2: Run test to verify it fails**

Run: `uv run python -m pytest tests/test_mcx_spreads_cli.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.run_mcx_goldm_spread_desk'`

- [x] **Step 3: Implement `scripts/run_mcx_goldm_spread_desk.py`**

Implement `build_parser()` and `main()` following `scripts/run_orb_option_seller_desk.py` conventions (UTF-8 stream guard, `setup_logging`, `load_config`, `get_kite_client`, `OrderManager(mode=mode, kite=kite, product="NRML")`, `--once` single-step exit, `KeyboardInterrupt` clean shutdown).

- [x] **Step 4: Run full test suite & static verification gates**

Run:
1. `uv run python -m ruff check .`
2. `uv run python -m mypy strategy/ scripts/run_mcx_goldm_spread_desk.py notifications/ tests/test_mcx_spreads_*.py`
3. `uv run python -m pytest -q`
4. `uv lock --check`
5. `docker compose config -q`
6. Live dry-run check (`PAPER` single step against live Kite MCX quotes): `uv run python scripts/run_mcx_goldm_spread_desk.py --paper --lots 2 --once`

Expected: All tests green, `0` ruff errors, `0` mypy errors, lock/compose checks pass, and `--paper --once` logs clean `GOLDM` DTE/EMA status and writes/preserves `data/mcx_goldm_spread_state.json`.

- [x] **Step 5: Commit**

```bash
git add scripts/run_mcx_goldm_spread_desk.py tests/test_mcx_spreads_cli.py
git commit -m "feat(mcx-spreads): add PAPER/LIVE GOLDM 2-lot CLI runner and smoke tests"
```

---

## Implementation Status (Completed 2026-12-10)

All 5 tasks plus post-review hardening and Docker integration are implemented and verified:
- **Strategy Upgrades Applied:** Entry window `5–14 DTE`, `TP_65` (`<= 35%` buyback), and `one_trade_per_expiry = True` (`blocked_expiry` persisted in `data/mcx_goldm_spread_state.json`).
- **Execution Hardening (`trading-code-review`):** Unresolved order deferral (`unresolved_order_id`), cumulative weighted-average exit fill tracking (`short_exit_price`, `long_exit_price`), and live broker position reconciliation.
- **Docker Integration:** Added `mcx-goldm-spread` target in `Dockerfile` and `mcx-goldm-spread-desk` (`--paper --symbol GOLDM --lots 2 --poll 60`) in `docker-compose.yml`.
- **Verification:** `pytest -q` (`326 passed`), `ruff check .` (`0` errors), `mypy` (`0` errors across 16 source files), `docker compose config -q`, and actual-desk Kite backtest (`scripts/backtest_goldm_desk_kite.py`: `+₹89,502` in 5M, `+₹73,447` in 7M).
