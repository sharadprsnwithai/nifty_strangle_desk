"""CLI runner for the MCX Directional Option-Selling Desk."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import List, Optional
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

# Add repo root to sys.path so scripts can import strategy modules
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv

from strategy.mcx_desk.config import load_config
from strategy.mcx_desk.desk import McxDirectionalDesk
from strategy.mcx_desk.session import session_for
from strategy.mcx_desk.watchdog import run_watchdog_once

from logging.handlers import RotatingFileHandler

IST = ZoneInfo("Asia/Kolkata")


def setup_logging(log_file: str = "logs/mcx_desk.log") -> None:
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s:%(lineno)d: %(message)s")

    root = logging.getLogger()
    root.setLevel(logging.INFO)

    # Avoid duplicate handlers if re-called
    if not any(isinstance(h, RotatingFileHandler) for h in root.handlers):
        rfh = RotatingFileHandler(log_path, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8")
        rfh.setFormatter(fmt)
        rfh.setLevel(logging.INFO)
        root.addHandler(rfh)

    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, RotatingFileHandler) for h in root.handlers):
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        sh.setLevel(logging.INFO)
        root.addHandler(sh)


logger = logging.getLogger("scripts.run_mcx_desk")


def _make_watchdog_flatten_fn(live: bool, state_file: Path):
    def flatten_positions(open_positions: List[dict]):
        if not open_positions:
            return
        logger.critical("🚨 WATCHDOG FLATTENING %d open positions due to stale heartbeat!", len(open_positions))
        now_dt = datetime.now(IST)

        if not live:
            try:
                raw = json.loads(state_file.read_text(encoding="utf-8"))
                for pos in raw.get("positions", []):
                    if pos.get("status") == "OPEN":
                        pos["status"] = "CLOSED"
                        pos["exit_reason"] = "WATCHDOG_HEARTBEAT_TIMEOUT"
                        pos["exit_time"] = now_dt.isoformat()
                tmp = state_file.with_suffix(".tmp")
                tmp.write_text(json.dumps(raw, indent=2), encoding="utf-8")
                os.replace(tmp, state_file)
                logger.info("Watchdog marked %d paper positions CLOSED.", len(open_positions))
            except Exception as e:
                logger.error("Failed to update paper state file on watchdog flatten: %s", e)
            return

        # LIVE mode: square off through Kite API
        try:
            from kite.client import get_kite_client
            from strategy.mcx_desk.models import McxPosition
            from strategy.mcx_desk.execution import McxExecutor
            from strategy.mcx_desk.order_manager import McxOrderManager

            kite = get_kite_client()
            om = McxOrderManager(kite)
            executor = McxExecutor(order_manager=om, paper_mode=False)

            syms = set()
            pos_objs: List[McxPosition] = []
            for d in open_positions:
                pos = McxPosition.from_dict(d)
                pos_objs.append(pos)
                syms.add(pos.short_leg.tradingsymbol)
                if pos.hedge_leg:
                    syms.add(pos.hedge_leg.tradingsymbol)

            kite_syms = [f"MCX:{s}" for s in syms]
            quote_map = kite.quote(kite_syms) if hasattr(kite, "quote") else {}
            # Only use quotes that actually carry a two-sided market. Substituting an empty
            # dict used to raise KeyError('bid') inside the exit ladder and abort the flatten
            # of *every* position (the whole body is one try block).
            quotes = {}
            missing = []
            for s in syms:
                q = quote_map.get(f"MCX:{s}") or {}
                if q.get("bid") and q.get("ask"):
                    quotes[s] = q
                else:
                    missing.append(s)
            if missing:
                logger.critical("Watchdog: no bid/ask for %s; those legs cannot be priced.", missing)

            closed_positions = []
            skipped_positions = []
            for pos in pos_objs:
                needed = [pos.short_leg.tradingsymbol]
                if pos.hedge_leg:
                    needed.append(pos.hedge_leg.tradingsymbol)
                if any(s not in quotes for s in needed):
                    logger.critical(
                        "Watchdog: skipping flatten of %s (%s) - missing quote. Retrying next poll.",
                        pos.position_id, pos.symbol,
                    )
                    skipped_positions.append(pos.position_id)
                    continue
                try:
                    closed = executor.exit_position(pos, quotes, reason="WATCHDOG_HEARTBEAT_TIMEOUT", now_ist=now_dt)
                    closed_positions.append(closed)
                except Exception as pos_err:
                    logger.critical("Watchdog: flatten of %s (%s) raised: %s", pos.position_id, pos.symbol, pos_err)
                    skipped_positions.append(pos.position_id)

            raw = json.loads(state_file.read_text(encoding="utf-8"))
            closed_map = {p.position_id: p.to_dict() for p in closed_positions}
            updated = []
            for p in raw.get("positions", []):
                pid = p.get("position_id")
                updated.append(closed_map[pid] if pid in closed_map else p)
            raw["positions"] = updated
            tmp = state_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(raw, indent=2), encoding="utf-8")
            os.replace(tmp, state_file)
            logger.info("Watchdog processed %d live positions and updated state file.", len(closed_positions))

            still_open = [
                p.position_id for p in closed_positions if getattr(p, "status", "CLOSED") != "CLOSED"
            ]
            unresolved = skipped_positions + still_open
            if unresolved:
                # Raising tells run_watchdog_once to report FLATTEN_FAILED and retry next poll
                # instead of latching the desk on a partial flatten.
                raise RuntimeError(f"Unflattened MCX positions remain: {unresolved}")
        except Exception as e:
            logger.critical("🚨 Live watchdog flatten failed: %s", e, exc_info=True)
            raise

    return flatten_positions


def _make_watchdog_alert_fn():
    from notifications.telegram import TelegramNotifier

    # Previously this constructed TelegramNotifier() with no arguments, which leaves
    # .enabled False, so every watchdog alert was silently dropped. Wire the env credentials.
    notifier = TelegramNotifier(
        bot_token=os.getenv("TELEGRAM_BOT_TOKEN"),
        chat_id=os.getenv("TELEGRAM_CHAT_ID"),
    )

    def alert(msg: str):
        logger.critical("🚨 [WATCHDOG ALERT] %s", msg)
        if not notifier.send_message(f"🚨 <b>[MCX WATCHDOG ALERT]</b>\n{msg}"):
            logger.error("Watchdog Telegram alert was NOT delivered (notifier disabled or send failed).")

    return alert


def main() -> int:
    load_dotenv()
    setup_logging()
    parser = argparse.ArgumentParser(description="MCX Commodities Directional Option-Selling Desk")
    parser.add_argument("--live", action="store_true", help="Run in LIVE broker mode (default: paper)")
    parser.add_argument("--loop", action="store_true", help="Run in a continuous monitoring loop")
    parser.add_argument("--watchdog", action="store_true", help="Run watchdog heartbeat monitor daemon")
    parser.add_argument("--poll-interval", type=int, default=10, help="Loop sleep interval in seconds")
    args = parser.parse_args()

    cfg = load_config()

    if args.watchdog:
        logger.info("Starting MCX Watchdog process...")
        state_file = Path(cfg.live_state_file if args.live else cfg.paper_state_file)
        flatten_fn = _make_watchdog_flatten_fn(live=args.live, state_file=state_file)
        alert_fn = _make_watchdog_alert_fn()
        while True:
            now = datetime.now(IST)
            sess = session_for(now.date())
            res = run_watchdog_once(
                heartbeat_path=cfg.heartbeat_file,
                state_path=state_file,
                latch_path=cfg.watchdog_latch_file,
                killswitch_path=cfg.killswitch_file,
                stale_seconds=cfg.watchdog_stale_seconds,
                flatten_fn=flatten_fn,
                alert_fn=alert_fn,
                now_ist=now,
                session=sess,
            )
            logger.debug("Watchdog status: %s", res)
            time.sleep(args.poll_interval)

    from kite.client import get_kite_client

    if args.live:
        if not cfg.live_enabled:
            logger.error("LIVE trading blocked: MCX_LIVE_ENABLED is not set to true.")
            return 1
        # The go-live gate module existed but was never called, so preflight/IV-warmup/
        # paper-trade/expectancy requirements were silently unenforced.
        from strategy.mcx_desk.live_gate import check_live_gates

        gates_ok, gate_failures = check_live_gates(cfg)
        if not gates_ok:
            logger.error("LIVE trading blocked by go-live gates: %s", "; ".join(gate_failures))
            return 1

    # Market data (quotes and historical bars) needs an authenticated client in BOTH modes;
    # paper mode simply never sends orders. Previously paper ran with kite=None, so it had no
    # bars and could never evaluate an entry.
    kite = None
    try:
        kite = get_kite_client()
    except Exception as e:
        if args.live:
            logger.critical("Cannot start LIVE MCX desk without a Kite session: %s", e)
            return 1
        logger.error("Paper MCX desk has no market data (Kite session unavailable): %s", e)

    desk = McxDirectionalDesk(cfg=cfg, paper_mode=not args.live, kite=kite)

    if not args.loop:
        res = desk.run_once()
        logger.info("Single run result: %s", res)
        return 0

    logger.info("Starting desk loop (mode=%s, interval=%ds)...", "LIVE" if args.live else "PAPER", args.poll_interval)
    last_fatal_alert_ts: float = 0.0
    fatal_error_count: int = 0
    was_market_open: Optional[bool] = None
    off_market_sleep_sec: int = 60  # sleep 60s when market is closed to save CPU & silence logs

    while True:
        sleep_duration = args.poll_interval
        try:
            res = desk.run_once()
            status = res.get("status")

            if status == "OFF_MARKET":
                next_open_str = res.get("next_open", "next trading session")
                if was_market_open is not False:
                    logger.info(
                        "MCX Market is CLOSED. All checks paused. Next session opens at %s. Sleeping efficiently (%ds loop)...",
                        next_open_str,
                        off_market_sleep_sec,
                    )
                    was_market_open = False
                else:
                    logger.debug("Desk tick (off-market): %s", res)
                sleep_duration = off_market_sleep_sec
            else:
                if was_market_open is False:
                    logger.info("MCX Market is now OPEN! Active trading & position monitoring engaged.")
                was_market_open = True
                logger.info("Desk tick: %s", res)
                sleep_duration = args.poll_interval

            fatal_error_count = 0  # reset consecutive error count on clean tick
        except Exception as e:
            fatal_error_count += 1
            logger.exception("Error in desk run loop (consecutive=%d): %s", fatal_error_count, e)
            now_ts = time.time()
            if (now_ts - last_fatal_alert_ts) >= 300.0:
                last_fatal_alert_ts = now_ts
                try:
                    count_suffix = f" (occurrence #{fatal_error_count})" if fatal_error_count > 1 else ""
                    desk.notifier.send_message(
                        f"🔥 <b>[MCX Desk FATAL ERROR]</b>{count_suffix}:\n"
                        f"<code>{type(e).__name__}: {str(e)[:300]}</code>\n"
                        "Please inspect container logs: <code>docker logs mcx_directional_desk</code>"
                    )
                except Exception as ne:
                    logger.warning("Failed to dispatch Telegram error alert: %s", ne)
        time.sleep(sleep_duration)


if __name__ == "__main__":
    sys.exit(main())
