# NIFTY 09:45 AM LLM Regime Router (Option 1 Implementation Plan)

> **Goal:** Coordinate NIFTY Directional ORB Desk and Non-Directional Strangle Desk using a Gemini LLM Regime Classifier evaluated at 09:45 AM IST, preventing dual-position conflicts and false breakouts.

---

## 1. Problem & Architecture Overview

* **The Timing Conflict:**
  * 30m ORB completes at 09:45 AM. The 09:45–09:50 candle closes at **09:50:00 AM**, where `DirectionalOrbDesk` currently checks for breakouts and enters.
  * `StrangleDesk` enters at **10:00:00 AM**, using a static `range >= 0.60%` filter.
  * If uncoordinated, Directional Desk enters at 09:50 AM and Strangle Desk may also enter at 10:00 AM, holding opposing positions and doubling margin.
* **The Solution (Option 1):**
  * At **09:45:00 AM IST**, `NiftyRegimeClassifier` runs once.
  * Computes 09:15–09:45 price action, technicals (ADX, MTF RSI, EMA9/21, VWAP), India VIX, and headlines.
  * Queries Gemini (`gemini-3.5-flash-lite`) for regime classification:
    * `DIRECTIONAL`: Arms `DirectionalOrbDesk` for 09:50 AM breakouts. Strangle Desk is marked `SKIPPED_DIRECTIONAL_REGIME`.
    * `NON_DIRECTIONAL`: Disarms `DirectionalOrbDesk` (blocks 09:50 entry). `StrangleDesk` enters at 10:00 AM.
    * `CASH_SKIP`: Both desks stand down.
  * **Fail-Safe:** If LLM is unreachable or times out (>8s), falls back deterministically to `range >= 0.60%`.

---

## 2. Proposed Changes

### Task 1: NIFTY Regime Classifier (`strategy/nifty_regime.py`)
* Create `NiftyRegimeClassifier` with:
  * `gather_0945_features(kite, now_dt)`: Extracts completed 5m candles, range %, ADX, RSI5, RSI15, VWAP, India VIX.
  * `evaluate(kite, now_dt, headlines=None) -> NiftyRegimeDecision`.
  * Fallback to heuristic rule if LLM call fails.
  * Atomic write to `data/nifty_regime.json`.
  * Append to audit log `data/nifty_regime_log.csv`.
* Add test suite `tests/test_nifty_regime.py`.

### Task 2: Directional Desk Integration (`strategy/directional_orb_desk.py`)
* In `DirectionalOrbDesk.step()`:
  * At 09:45+, reads `data/nifty_regime.json` (or calls classifier if not present).
  * If regime is NOT `DIRECTIONAL`: stays `IDLE`, logs message, and suppresses 09:50 AM breakout trade.
  * If regime IS `DIRECTIONAL`: proceeds with breakout scanning and entry.
* Add unit tests in `tests/test_directional_orb_desk.py`.

### Task 3: Strangle Desk Integration (`strategy/strangle_desk.py`)
* In `StrangleDesk.run_session()`:
  * At 10:00 AM entry, inspects `data/nifty_regime.json`.
  * If regime == `DIRECTIONAL` or `CASH_SKIP`: aborts entry with status `SKIPPED_DIRECTIONAL_REGIME` or `SKIPPED_CASH_REGIME` and alerts Telegram.
  * If regime == `NON_DIRECTIONAL`: proceeds with normal 10:00 AM strangle entry.
* Add unit tests in `tests/test_strategy_cli.py`.

### Task 4: CLI Runner (`scripts/run_nifty_regime.py`)
* Standalone script to test/run regime classification at 09:45 AM on demand.
