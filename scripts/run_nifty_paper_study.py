"""Forward-test both NIFTY desks on Kite quotes with paper execution only."""
import argparse
import json
import logging
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time as clock
from pathlib import Path
from zoneinfo import ZoneInfo

from kite.client import get_kite_client
from strategy.costs import calculate_trade_costs
from strategy.directional_orb_desk import DirectionalOrbDesk
from strategy.holidays import is_market_open
from strategy.nifty_regime import NiftyRegimeClassifier
from strategy.order_manager import OrderManager
from strategy.strangle_desk import StrangleDesk

ROOT = Path("data/nifty_paper_study")
IST = ZoneInfo("Asia/Kolkata")
LOG = logging.getLogger("nifty.paper.study")


def desk_net(folder, status, completed, expected_legs):
    if status != completed:
        if status == "IDLE" or str(status).startswith("SKIPPED_"):
            return 0.0
        raise ValueError(f"Incomplete desk outcome: {status}")
    rows = [json.loads(line) for line in (folder / "stop_diagnostics.jsonl").read_text().splitlines()]
    if len(rows) != expected_legs or any(row["mode"] != "PAPER" for row in rows):
        raise ValueError("Paper exit records do not match the completed position")
    return round(sum(calculate_trade_costs(row["entry_price"], row["exit_price"], row["quantity"])["net_pnl"]
                     for row in rows), 2)


def run_day(folder, kite):
    # Each dated directory isolates reloads and prevents historical fills entering today's comparison.
    interrupted = (folder / "started").exists()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "started").touch()
    complete = not interrupted and datetime.now(IST).time() < clock(9, 46)
    orb = DirectionalOrbDesk(OrderManager("PAPER"), state_file=folder / "orb/state.json")
    strangle = StrangleDesk(OrderManager("PAPER"), state_file=folder / "strangle/state.json")
    gateway = NiftyRegimeClassifier(state_file=folder / "regime.json", log_file=folder / "regime.csv")
    instruments = kite.instruments("NFO")
    decision = None
    strangle_job = None
    previous_tick = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as pool:
        while datetime.now(IST).time() < clock(15, 30):
            now = datetime.now(IST).replace(tzinfo=None)
            if time.monotonic() - previous_tick > 60:
                complete = False
            previous_tick = time.monotonic()
            if decision is None and now.time() >= clock(9, 45, 5):
                decision = gateway.evaluate_0945(kite, now_dt=now)
            if strangle_job is None and now.time() >= clock(10):
                resumed = strangle.load_state()
                if now.time() < clock(10, 1) or resumed:
                    strangle_job = pool.submit(strangle.run_session, kite=kite, lots=2,
                                            strategy_max_loss=10000, max_adr14=220,
                                            enforce_regime=False, check_market_hours=True)
                else:
                    complete = False
            orb.step(kite, instruments, lots=2, max_loss_rs=6000, enforce_regime=False,
                     now_dt=now, candle_buffer_sec=5, orb_buffer_sec=5)
            if now.time() >= clock(15, 15) and orb.state["status"] in ("IDLE", "CLOSED") and strangle_job and strangle_job.done():
                break
            time.sleep(5)
        state = strangle_job.result() if strangle_job else {}
    result = {"date": folder.name, "coverage_complete": complete, "regime": decision.regime if decision else None,
              "orb_status": orb.state["status"], "strangle_status": (state or {}).get("status")}
    try:
        orb_net = desk_net(folder / "orb", result["orb_status"], "CLOSED", 1)
        strangle_net = desk_net(folder / "strangle", result["strangle_status"], "COMPLETED",
                                2 + int(bool((state or {}).get("rolled"))))
        if decision is None or not decision.features:
            complete = False
        result.update(coverage_complete=complete, orb_net=orb_net, strangle_net=strangle_net,
                      routed_net={"DIRECTIONAL": orb_net, "NON_DIRECTIONAL": strangle_net, "CASH_SKIP": 0}.get(result["regime"]))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        result.update(coverage_complete=False, error=str(exc))
    tmp = folder / "summary.tmp"
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(folder / "summary.json")
    LOG.info("Paper session: %s", result)


def report():
    rows = [json.loads(p.read_text()) for p in sorted(ROOT.glob("*/summary.json"))]
    rows = [r for r in rows if r["coverage_complete"]]
    print(f"{len(rows)} fully observed paper sessions")
    if rows:
        for key in ("routed_net", "orb_net", "strangle_net"):
            values = [r[key] for r in rows]
            print(f"{key}: net Rs {sum(values):,.2f}, worst day Rs {min(values):,.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true")
    if parser.parse_args().report:
        report()
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=ROOT / "monitor.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    # OS releases the database lock even when the process is killed.
    lock = sqlite3.connect(ROOT / "monitor.lock", timeout=0)
    lock.execute("BEGIN EXCLUSIVE")
    LOG.info("Paper monitor started")
    while True:
        now = datetime.now(IST)
        folder = ROOT / now.date().isoformat()
        if is_market_open(now)[0] and now.time() < clock(15, 30) and not (folder / "summary.json").exists():
            try:
                run_day(folder, get_kite_client())
            except Exception:
                LOG.exception("Paper session interrupted")
        time.sleep(15)


if __name__ == "__main__":
    main()
