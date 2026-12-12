from datetime import date, datetime, timedelta
import logging
from pathlib import Path
from typing import Any, Dict, List

from kiteconnect.exceptions import TokenException
import requests

from strategy.mcx_spreads.desk import McxGoldmSpreadDesk
from strategy.mcx_spreads.models import McxSpreadConfig
from strategy.order_manager import OrderManager


class FakeKite:
    def __init__(
        self,
        fut_ltp: float = 129056.0,
        short_bid: float = 2988.5,
        short_ask: float = 2996.0,
        long_bid: float = 1648.5,
        long_ask: float = 1654.0,
    ) -> None:
        self.fut_ltp = fut_ltp
        self.short_bid = short_bid
        self.short_ask = short_ask
        self.long_bid = long_bid
        self.long_ask = long_ask

    def instruments(self, exchange: Any = None) -> List[Dict[str, Any]]:
        return [
            {
                "name": "GOLDM",
                "instrument_type": "PE",
                "expiry": date(2026, 12, 29),
                "tradingsymbol": "GOLDM26DEC128000PE",
                "strike": 128000.0,
                "instrument_token": 101,
            },
            {
                "name": "GOLDM",
                "instrument_type": "PE",
                "expiry": date(2026, 12, 29),
                "tradingsymbol": "GOLDM26DEC124000PE",
                "strike": 124000.0,
                "instrument_token": 102,
            },
            {
                "name": "GOLDM",
                "instrument_type": "FUT",
                "expiry": date(2027, 1, 5),
                "tradingsymbol": "GOLDM27JANFUT",
                "strike": 0.0,
                "instrument_token": 201,
            },
        ]

    def historical_data(self, token: Any, from_dt: Any, to_dt: Any, interval: str) -> List[Dict[str, Any]]:
        return [{"date": date(2026, 11, 1) + timedelta(days=i), "close": 122000.0 + i * 200.0} for i in range(40)]

    def ltp(self, *syms: Any) -> Dict[str, Any]:
        return {"MCX:GOLDM27JANFUT": {"last_price": self.fut_ltp}}

    def quote(self, syms: Any) -> Dict[str, Any]:
        return {
            "MCX:GOLDM27JANFUT": {
                "last_price": self.fut_ltp,
                "oi": 5000,
                "depth": {"buy": [{"price": self.fut_ltp - 5}], "sell": [{"price": self.fut_ltp + 5}]},
            },
            "MCX:GOLDM26DEC128000PE": {
                "last_price": 0.5 * (self.short_bid + self.short_ask),
                "oi": 2400,
                "depth": {"buy": [{"price": self.short_bid}], "sell": [{"price": self.short_ask}]},
            },
            "MCX:GOLDM26DEC124000PE": {
                "last_price": 0.5 * (self.long_bid + self.long_ask),
                "oi": 2100,
                "depth": {"buy": [{"price": self.long_bid}], "sell": [{"price": self.long_ask}]},
            },
        }

    def positions(self) -> Dict[str, Any]:
        return {"net": [], "day": []}


def test_desk_paper_entry_json_persistence_and_tp50_exit(tmp_path: Path) -> None:
    state_path = tmp_path / "mcx_goldm_spread_state.json"
    ledger_path = tmp_path / "ledger.csv"
    cfg = McxSpreadConfig(symbol="GOLDM", lots=2, mode="PAPER", state_file=str(state_path))
    kite = FakeKite()
    desk = McxGoldmSpreadDesk(
        kite=kite,
        order_manager=OrderManager("PAPER", product="NRML"),
        config=cfg,
        ledger_path=ledger_path,
    )

    # Dec 21, 2026 at 18:05 IST -> 8 DTE to Dec 29, bullish -> enters GOLDM 2-lot Bull Put Spread
    res1 = desk.step(now_ist=datetime(2026, 12, 21, 18, 5))
    assert res1["action"] == "ENTERED"
    assert state_path.exists()

    # Reload from JSON in a fresh desk instance to verify crash-recovery persistence
    desk2 = McxGoldmSpreadDesk(
        kite=kite,
        order_manager=OrderManager("PAPER", product="NRML"),
        config=cfg,
        ledger_path=ledger_path,
    )
    assert desk2.state.status == "OPEN"
    assert desk2.state.lots == 2
    assert desk2.state.long_filled_qty == 2
    assert desk2.state.short_filled_qty == 2

    # Dec 24, 2026 at 14:00 IST -> spread decays to <= 50% of entry credit -> TP_50 exit
    kite.short_bid, kite.short_ask = 650.0, 660.0
    kite.long_bid, kite.long_ask = 260.0, 270.0
    res2 = desk2.step(now_ist=datetime(2026, 12, 24, 14, 0))
    assert res2["action"] == "EXITED"
    assert res2["reason"] == "TP_50"
    assert res2["net_pnl"] > 0
    assert desk2.state.status == "IDLE"
    assert len(desk2.state.closed_trades) == 1
    assert ledger_path.exists()


def test_desk_blocks_same_expiry_reentry_after_sl_100(tmp_path: Path) -> None:
    state_path = tmp_path / "mcx_goldm_spread_state.json"
    cfg = McxSpreadConfig(
        symbol="GOLDM",
        lots=2,
        mode="PAPER",
        block_reentry_on_sl=True,
        state_file=str(state_path),
    )
    kite = FakeKite()
    desk = McxGoldmSpreadDesk(
        kite=kite,
        order_manager=OrderManager("PAPER", product="NRML"),
        config=cfg,
        ledger_path=tmp_path / "ledger.csv",
    )
    assert desk.step(now_ist=datetime(2026, 12, 21, 18, 5))["action"] == "ENTERED"

    # Trigger SL_100 (buyback >= 2x 1334.5)
    kite.short_bid, kite.short_ask = 3500.0, 3510.0
    kite.long_bid, kite.long_ask = 600.0, 610.0
    exit_res = desk.step(now_ist=datetime(2026, 12, 22, 14, 0))
    assert exit_res["action"] == "EXITED"
    assert exit_res["reason"] == "SL_100"
    assert desk.state.blocked_expiry == "2026-12-29"

    # Next day inside same expiry: re-entry must stay blocked
    kite.short_bid, kite.short_ask = 2988.5, 2996.0
    kite.long_bid, kite.long_ask = 1648.5, 1654.0
    next_res = desk.step(now_ist=datetime(2026, 12, 23, 18, 5))
    assert next_res["action"] == "IDLE"
    assert "Already traded expiry" in next_res["reason"]


def test_desk_blocks_same_expiry_reentry_after_tp_65(tmp_path: Path) -> None:
    state_path = tmp_path / "mcx_goldm_spread_state.json"
    cfg = McxSpreadConfig(
        symbol="GOLDM",
        lots=2,
        mode="PAPER",
        dte_min=5,
        dte_max=14,
        tp_pct=0.65,
        one_trade_per_expiry=True,
        state_file=str(state_path),
    )
    kite = FakeKite()
    desk = McxGoldmSpreadDesk(
        kite=kite,
        order_manager=OrderManager("PAPER", product="NRML"),
        config=cfg,
        ledger_path=tmp_path / "ledger.csv",
    )
    assert desk.step(now_ist=datetime(2026, 12, 18, 18, 5))["action"] == "ENTERED"

    kite.short_bid, kite.short_ask = 650.0, 660.0
    kite.long_bid, kite.long_ask = 260.0, 270.0
    win_res = desk.step(now_ist=datetime(2026, 12, 21, 14, 0))
    assert win_res["action"] == "EXITED"
    assert win_res["reason"] == "TP_65"

    # Next day inside same expiry: must NOT re-enter after TP_65
    kite.short_bid, kite.short_ask = 2988.5, 2996.0
    kite.long_bid, kite.long_ask = 1648.5, 1654.0
    re_res = desk.step(now_ist=datetime(2026, 12, 22, 18, 5))
    assert re_res["action"] == "IDLE"
    assert "Already traded expiry" in re_res["reason"]


def test_desk_exits_at_t_minus_1_before_expiry(tmp_path: Path) -> None:
    state_path = tmp_path / "mcx_goldm_spread_state.json"
    cfg = McxSpreadConfig(symbol="GOLDM", lots=2, mode="PAPER", state_file=str(state_path))
    kite = FakeKite()
    desk = McxGoldmSpreadDesk(
        kite=kite,
        order_manager=OrderManager("PAPER", product="NRML"),
        config=cfg,
        ledger_path=tmp_path / "ledger.csv",
    )
    assert desk.step(now_ist=datetime(2026, 12, 21, 18, 5))["action"] == "ENTERED"

    # Dec 28, 2026 at 18:05 IST -> 1 DTE to Dec 29 expiry -> mandatory EXPIRY_T_MINUS_1 exit
    res = desk.step(now_ist=datetime(2026, 12, 28, 18, 5))
    assert res["action"] == "EXITED"
    assert res["reason"] == "EXPIRY_T_MINUS_1"
    assert desk.state.status == "IDLE"


def test_desk_recovers_orphaned_wing_from_json_after_crash(tmp_path: Path) -> None:
    state_path = tmp_path / "mcx_goldm_spread_state.json"
    from strategy.state_store import JsonStateStore

    JsonStateStore(state_path, enable_fallback=False).save(
        {
            "status": "ENTERING_SHORT",
            "symbol": "GOLDM",
            "direction": "BULL",
            "opt_type": "PE",
            "opt_expiry": "2026-12-29",
            "fut_symbol": "MCX:GOLDM27JANFUT",
            "short_tsym": "MCX:GOLDM26DEC128000PE",
            "long_tsym": "MCX:GOLDM26DEC124000PE",
            "lots": 2,
            "long_filled_qty": 2,
            "short_filled_qty": 0,
            "long_entry_price": 1654.0,
            "short_entry_price": 0.0,
            "entry_credit": 0.0,
        }
    )
    cfg = McxSpreadConfig(symbol="GOLDM", lots=2, mode="PAPER", state_file=str(state_path))
    desk = McxGoldmSpreadDesk(
        kite=FakeKite(),
        order_manager=OrderManager("PAPER", product="NRML"),
        config=cfg,
        ledger_path=tmp_path / "ledger.csv",
    )
    res = desk.step(now_ist=datetime(2026, 12, 22, 18, 5))
    assert res["action"] == "EXITED"
    assert res["reason"] == "CRASH_RECOVERY"
    assert desk.state.status == "IDLE"


def test_desk_promotes_unresolved_entry_short_when_complete(tmp_path: Path) -> None:
    class DelayedShortEntryOM(OrderManager):
        def get_order_status(self, order_id: str) -> Dict[str, Any]:
            if order_id == "ORD_SHORT_UNRES":
                return {
                    "order_id": order_id,
                    "status": "COMPLETE",
                    "filled_quantity": 2,
                    "pending_quantity": 0,
                    "average_price": 2988.5,
                }
            return super().get_order_status(order_id)

    state_path = tmp_path / "mcx_goldm_spread_state.json"
    from strategy.state_store import JsonStateStore

    JsonStateStore(state_path, enable_fallback=False).save(
        {
            "status": "ENTERING_SHORT",
            "symbol": "GOLDM",
            "direction": "BULL",
            "opt_type": "PE",
            "opt_expiry": "2026-12-29",
            "fut_symbol": "MCX:GOLDM27JANFUT",
            "short_tsym": "MCX:GOLDM26DEC128000PE",
            "long_tsym": "MCX:GOLDM26DEC124000PE",
            "lots": 2,
            "long_filled_qty": 2,
            "short_filled_qty": 0,
            "long_entry_price": 1654.0,
            "short_entry_price": 0.0,
            "entry_credit": 0.0,
            "unresolved_order_id": "ORD_SHORT_UNRES",
            "unresolved_order_side": "ENTRY_SHORT",
        }
    )
    cfg = McxSpreadConfig(symbol="GOLDM", lots=2, mode="PAPER", state_file=str(state_path))
    desk = McxGoldmSpreadDesk(
        kite=FakeKite(),
        order_manager=DelayedShortEntryOM("PAPER", product="NRML"),
        config=cfg,
        ledger_path=tmp_path / "ledger.csv",
    )
    res = desk.step(now_ist=datetime(2026, 12, 22, 18, 5))
    assert res["action"] == "HOLD"
    assert desk.state.status == "OPEN"
    assert desk.state.entry_credit == 1334.5


def test_desk_emits_structured_decision_and_warning_logs(tmp_path: Path, caplog: Any) -> None:
    caplog.set_level(logging.DEBUG, logger="strategy.mcx_spreads.desk")
    state_path = tmp_path / "mcx_goldm_spread_state.json"
    cfg = McxSpreadConfig(symbol="GOLDM", lots=2, mode="PAPER", state_file=str(state_path))
    kite = FakeKite(fut_ltp=129056.0, short_bid=2988.5, short_ask=2996.0, long_bid=1648.5, long_ask=1654.0)
    desk = McxGoldmSpreadDesk(
        kite=kite,
        order_manager=OrderManager("PAPER", product="NRML"),
        config=cfg,
        ledger_path=tmp_path / "ledger.csv",
    )
    assert any("Initialized fresh IDLE state" in r.message and r.levelno == logging.INFO for r in caplog.records)

    # First liquidity skip emits WARNING; identical same-day repeat downgrades to DEBUG
    caplog.clear()
    kite.short_bid, kite.short_ask = 2000.0, 2900.0  # wide spread > max_spread_pct
    res_skip1 = desk.step(now_ist=datetime(2026, 12, 21, 18, 5))
    assert res_skip1["action"] == "SKIPPED_LIQUIDITY"
    warn_recs_1 = [r for r in caplog.records if "SKIPPED_LIQUIDITY" in r.message and r.levelno == logging.WARNING]
    assert len(warn_recs_1) == 1

    caplog.clear()
    res_skip2 = desk.step(now_ist=datetime(2026, 12, 21, 18, 6))
    assert res_skip2["action"] == "SKIPPED_LIQUIDITY"
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("SKIPPED_LIQUIDITY" in r.message and r.levelno == logging.DEBUG for r in caplog.records)

    # Valid entry emits Entry signal + Spread ENTERED at INFO
    caplog.clear()
    kite.short_bid, kite.short_ask = 2988.5, 2996.0
    res_ent = desk.step(now_ist=datetime(2026, 12, 21, 18, 10))
    assert res_ent["action"] == "ENTERED"
    assert any("Entry signal BULL" in r.message and r.levelno == logging.INFO for r in caplog.records)
    assert any("Spread ENTERED (BULL)" in r.message and r.levelno == logging.INFO for r in caplog.records)

    # Missing bid/ask during monitor emits WARNING
    caplog.clear()
    kite.short_bid, kite.short_ask = 0.0, 0.0
    res_hold = desk.step(now_ist=datetime(2026, 12, 22, 14, 0))
    assert res_hold["action"] == "HOLD"
    assert any("Missing live bid/ask during monitor" in r.message and r.levelno == logging.WARNING for r in caplog.records)

    # Exit triggers INFO logs for trigger and completion
    caplog.clear()
    kite.short_bid, kite.short_ask = 650.0, 660.0
    kite.long_bid, kite.long_ask = 260.0, 270.0
    res_exit = desk.step(now_ist=datetime(2026, 12, 24, 14, 0))
    assert res_exit["action"] == "EXITED"
    assert any("Exit triggered (TP_50)" in r.message and r.levelno == logging.INFO for r in caplog.records)
    assert any("Spread EXITED (TP_50)" in r.message and r.levelno == logging.INFO for r in caplog.records)


def test_desk_live_reconciliation_empty_and_sign_guards(tmp_path: Path, caplog: Any) -> None:
    caplog.set_level(logging.WARNING, logger="strategy.mcx_spreads.desk")

    class LivePosKite(FakeKite):
        def __init__(self) -> None:
            super().__init__()
            self.pos_payload: Dict[str, Any] = {"net": [], "day": []}

        def positions(self) -> Dict[str, Any]:
            return self.pos_payload

    state_path = tmp_path / "mcx_live_state.json"
    from strategy.state_store import JsonStateStore

    def _seed_open() -> None:
        JsonStateStore(state_path, enable_fallback=False).save(
            {
                "status": "OPEN",
                "symbol": "GOLDM",
                "direction": "BULL",
                "opt_type": "PE",
                "opt_expiry": "2026-12-29",
                "fut_symbol": "MCX:GOLDM27JANFUT",
                "short_tsym": "MCX:GOLDM26DEC128000PE",
                "long_tsym": "MCX:GOLDM26DEC124000PE",
                "lots": 2,
                "long_filled_qty": 2,
                "short_filled_qty": 2,
                "long_entry_price": 1654.0,
                "short_entry_price": 2988.5,
                "entry_credit": 1334.5,
            }
        )

    _seed_open()
    kite = LivePosKite()
    cfg = McxSpreadConfig(symbol="GOLDM", lots=2, mode="LIVE", state_file=str(state_path))
    desk = McxGoldmSpreadDesk(kite=kite, order_manager=OrderManager("PAPER", product="NRML"), config=cfg)

    # 1. Sign mismatch (+2 short or -2 long) must preserve OPEN state and warn
    kite.pos_payload = {
        "net": [
            {"exchange": "MCX", "tradingsymbol": "GOLDM26DEC128000PE", "quantity": 2},
            {"exchange": "MCX", "tradingsymbol": "GOLDM26DEC124000PE", "quantity": 2},
        ]
    }
    res_sign = desk.step(now_ist=datetime(2026, 12, 22, 14, 0))
    assert res_sign["action"] == "HOLD"
    assert desk.state.status == "OPEN"
    assert any("sign mismatch" in r.message for r in caplog.records)

    # 2. Single empty net-position list defers reset (1/2); second consecutive empty resets to IDLE
    caplog.clear()
    kite.pos_payload = {"net": []}
    res_emp1 = desk.step(now_ist=datetime(2026, 12, 22, 14, 1))
    assert res_emp1["action"] == "HOLD"
    assert desk.state.status == "OPEN"
    assert any("(1/2)" in r.message for r in caplog.records)

    res_emp2 = desk.step(now_ist=datetime(2026, 12, 22, 14, 2))
    assert res_emp2["action"] == "RECONCILED_FLAT"
    assert desk.state.status == "IDLE"

    # 3. Non-empty net with zero qty for this spread resets immediately
    _seed_open()
    desk.load_state()
    kite.pos_payload = {"net": [{"exchange": "MCX", "tradingsymbol": "OTHER_SYM", "quantity": 1}]}
    res_flat = desk.step(now_ist=datetime(2026, 12, 22, 14, 3))
    assert res_flat["action"] == "RECONCILED_FLAT"
    assert desk.state.status == "IDLE"


def test_desk_syncs_order_manager_kite_on_refresh_and_handles_network_errors(tmp_path: Path) -> None:
    class FlakyKite(FakeKite):
        def __init__(self) -> None:
            super().__init__()
            self.fail_token_once = True
            self.fail_net = False

        def instruments(self, exchange: Any = None) -> List[Dict[str, Any]]:
            if self.fail_net:
                raise requests.ConnectionError("transient network drop")
            if self.fail_token_once:
                self.fail_token_once = False
                raise TokenException("session expired")
            return super().instruments(exchange)

    fresh_kite = FakeKite()
    om = OrderManager("LIVE", kite=FakeKite(), product="NRML")
    cfg = McxSpreadConfig(symbol="GOLDM", lots=2, mode="LIVE", state_file=str(tmp_path / "state.json"))
    desk = McxGoldmSpreadDesk(
        kite=FlakyKite(),
        order_manager=om,
        config=cfg,
        session_refresher=lambda k, force_login=False: fresh_kite,
        ledger_path=tmp_path / "ledger.csv",
    )

    # First call hits TokenException on instruments() -> refreshes desk.kite AND om.kite
    res = desk.step(now_ist=datetime(2026, 12, 21, 18, 5))
    assert res["action"] in {"ENTERED", "ENTRY_FAILED"} or desk.kite is fresh_kite
    assert desk.kite is fresh_kite
    assert om.kite is fresh_kite

    # Next transient requests.ConnectionError inside step() returns ERROR instead of crashing
    flaky = FlakyKite()
    flaky.fail_net = True
    desk.kite = flaky
    desk._instruments_cache_date = None
    desk.state.status = "IDLE"
    desk.state.blocked_expiry = ""
    err_res = desk.step(now_ist=datetime(2026, 12, 22, 18, 5))
    assert err_res["action"] == "ERROR"
    assert "transient network drop" in err_res["error"]


def test_desk_t_minus_1_exits_even_with_zero_long_bid_and_runtime_error_notifies(tmp_path: Path) -> None:
    sent: List[str] = []

    class FakeNotifier:
        def send_message(self, msg: str) -> None:
            sent.append(msg)

    cfg = McxSpreadConfig(symbol="GOLDM", lots=1, mode="PAPER", state_file=str(tmp_path / "state.json"))
    kite = FakeKite(fut_ltp=129056.0, short_bid=2988.5, short_ask=2996.0, long_bid=1648.5, long_ask=1654.0)
    desk = McxGoldmSpreadDesk(
        kite=kite,
        order_manager=OrderManager("PAPER", product="NRML"),
        config=cfg,
        notifier=FakeNotifier(),
        ledger_path=tmp_path / "ledger.csv",
    )
    assert desk.step(now_ist=datetime(2026, 12, 21, 18, 10))["action"] == "ENTERED"

    # Zero long bid on T-1 evening must still trigger EXPIRY_T_MINUS_1 instead of HOLD
    kite.long_bid = 0.0
    kite.short_ask = 2500.0
    res_t1 = desk.step(now_ist=datetime(2026, 12, 28, 18, 5))
    assert res_t1["action"] == "EXITED"
    assert res_t1["reason"] == "EXPIRY_T_MINUS_1"

    # RuntimeError inside step() must be caught and alerted via Telegram
    def boom_instruments(_ex: Any = None) -> List[Dict[str, Any]]:
        raise RuntimeError("Kite rate-limit breaker")

    desk.state.blocked_expiry = ""
    desk._instruments_cache_date = None
    setattr(kite, "instruments", boom_instruments)
    err_res = desk.step(now_ist=datetime(2026, 12, 22, 18, 15))
    assert err_res["action"] == "ERROR"
    assert any("Kite rate-limit breaker" in m for m in sent)


def test_desk_sl_100_exit_retry_preserves_blocked_expiry(tmp_path: Path) -> None:
    cfg = McxSpreadConfig(
        symbol="GOLDM",
        lots=1,
        mode="PAPER",
        block_reentry_on_sl=True,
        state_file=str(tmp_path / "state.json"),
    )
    kite = FakeKite(fut_ltp=129056.0, short_bid=2988.5, short_ask=2996.0, long_bid=1648.5, long_ask=1654.0)
    desk = McxGoldmSpreadDesk(
        kite=kite,
        order_manager=OrderManager("PAPER", product="NRML"),
        config=cfg,
        ledger_path=tmp_path / "ledger.csv",
    )
    assert desk.step(now_ist=datetime(2026, 12, 21, 18, 10))["action"] == "ENTERED"
    assert desk.state.entry_credit == 1334.5

    # Simulate SL_100 trigger where short exit failed and left state in EXITING_SHORT
    kite.short_ask = 4400.0
    kite.long_bid = 1600.0
    desk.state.status = "EXITING_SHORT"
    desk.state.pending_exit_reason = "SL_100"
    desk.save_state()

    res = desk.step(now_ist=datetime(2026, 12, 22, 18, 15))
    assert res["action"] == "EXITED"
    assert res["reason"] == "SL_100"
    assert desk.state.blocked_expiry == "2026-12-29"


def test_desk_allows_same_expiry_reentry_after_sl_100_by_default(tmp_path: Path) -> None:
    cfg = McxSpreadConfig(symbol="GOLDM", lots=2, mode="PAPER", state_file=str(tmp_path / "state.json"))
    assert cfg.block_reentry_on_sl is False
    kite = FakeKite()
    desk = McxGoldmSpreadDesk(
        kite=kite,
        order_manager=OrderManager("PAPER", product="NRML"),
        config=cfg,
        ledger_path=tmp_path / "ledger.csv",
    )
    assert desk.step(now_ist=datetime(2026, 12, 21, 18, 5))["action"] == "ENTERED"

    kite.short_bid, kite.short_ask = 3500.0, 3510.0
    kite.long_bid, kite.long_ask = 600.0, 610.0
    exit_res = desk.step(now_ist=datetime(2026, 12, 22, 14, 0))
    assert exit_res["action"] == "EXITED"
    assert exit_res["reason"] == "SL_100"
    assert desk.state.blocked_expiry == ""

    kite.short_bid, kite.short_ask = 2988.5, 2996.0
    kite.long_bid, kite.long_ask = 1648.5, 1654.0
    next_res = desk.step(now_ist=datetime(2026, 12, 23, 18, 5))
    assert next_res["action"] == "ENTERED"
