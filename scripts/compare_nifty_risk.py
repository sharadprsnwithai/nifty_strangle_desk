"""Compare NIFTY naked shorts and hedged variants using cached marks or a Kite paper session."""
import argparse
import json
import math
import time as clock
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from tabulate import tabulate

from kite.client import get_kite_client
from strategy.directional_orb_desk import DirectionalOrbDesk
from strategy.event_calendar import event_day_name
from strategy.holidays import is_market_open
from strategy.nifty_risk_study import EXIT, ORB_CUTOFF, Quote, RiskStudy, Strike
from strategy.option_chain import NIFTY_INDEX_TOKEN, fetch_daily_atr, resolve_target_expiry

IST = ZoneInfo("Asia/Kolkata")
FIRST_ORB = time(9, 50)
STRANGLE_ENTRY = time(10)
LAST_SAMPLE = time(15, 29)
FIVE_MINUTES = timedelta(minutes=5)


def completed_opening(bars: pd.DataFrame, session: date, count: int) -> pd.DataFrame:
    expected = pd.date_range(datetime.combine(session, time(9, 15)), periods=count, freq="5min")
    times = bars["date"].dt.tz_convert(IST).dt.tz_localize(None)
    result = bars.loc[times.isin(expected)]
    return result if list(times.loc[result.index]) == list(expected) else result.iloc[:0]


def orb_strike(bars: pd.DataFrame, now: datetime) -> Strike | None:
    if not FIRST_ORB <= now.time() <= ORB_CUTOFF or completed_opening(bars, now.date(), 6).empty:
        return None
    signal = DirectionalOrbDesk.evaluate_signal(
        bars, target_date=now.date(), now_dt=now, min_adx=18, max_orb_width_pct=0
    )
    if signal is None or signal["bar_time"] != (now - FIVE_MINUTES).strftime("%H:%M"):
        return None
    option_type = signal["opt_type"]
    atm = round(signal["spot"] / 50) * 50
    return option_type, atm - 100 if option_type == "PE" else atm + 100


def strangle_entry(
    opening: pd.DataFrame, spot: float, atr: float,
) -> tuple[tuple[Strike, ...], float | None]:
    offset = max(1.25 * atr, 150.0)
    shorts = (("CE", round((spot + offset) / 50) * 50), ("PE", round((spot - offset) / 50) * 50))
    if opening.empty:
        return shorts, None
    range_pct = 100 * (opening["high"].max() - opening["low"].min()) / opening["open"].iloc[0]
    return shorts, float(range_pct)


def run_cached(args: argparse.Namespace) -> list[dict]:
    from strategy.backtest import calculate_daily_atr
    from strategy.options_model import black_76_price, compute_fractional_dte

    bars = pd.read_parquet(args.cache).sort_values("date").reset_index(drop=True)
    bars["date"] = pd.to_datetime(bars["date"], utc=True).dt.tz_convert(IST)
    bars["session"] = bars["date"].dt.date
    bars = bars[bars["date"].dt.day_of_week < 5]
    atr = calculate_daily_atr(bars)
    sessions = set(bars["session"])
    if not sessions:
        return []
    history_end = max(sessions)
    results = []
    for session, day in bars.groupby("session", sort=True):
        if not args.start <= session <= args.end or event_day_name(session):
            continue
        # Regular Tuesday series. For an observed exchange closure, use the
        # preceding observed session. The Kite study uses the actual contract master.
        tuesday = session + timedelta(days=(1 - session.weekday()) % 7)
        expiry = tuesday
        while expiry <= history_end and expiry not in sessions:
            expiry -= timedelta(days=1)
        if expiry <= session:
            expiry = tuesday + timedelta(days=7)
            while expiry <= history_end and expiry not in sessions:
                expiry -= timedelta(days=1)
        lot_size = 75 if expiry <= date(2025, 12, 30) else 65
        study = RiskStudy(session, args.lots * lot_size, args.wing_width, args.morning_range,
                          args.risk_budget, args.orb_delta)
        recent = bars.loc[bars["session"].between(session - timedelta(days=10), session)]
        opening = completed_opening(day, session, 9)
        # Exclude incomplete sessions before comparison. Both strategies see the
        # same dates and the same completed bars.
        expected = pd.date_range(datetime.combine(session, time(9, 15), IST),
                                 datetime.combine(session, time(15, 5), IST), freq="5min")
        observed = day.loc[day["date"] <= expected[-1], "date"]
        if list(observed) != list(expected) or not math.isfinite(atr[session]):
            continue
        for row in day.itertuples(index=False):
            now = (row.date + FIVE_MINUTES).to_pydatetime().replace(tzinfo=None)
            if now.time() < FIRST_ORB:
                continue
            if now.time() > EXIT:
                break
            orb_waiting = study.variants["orb_baseline"].status == "WAITING"
            strike = orb_strike(recent, now) if orb_waiting else None
            shorts, width = strangle_entry(opening, row.close, atr[session]) if now.time() == STRANGLE_ENTRY else ((), None)
            iv = float(row.vix) / 100
            dte = compute_fractional_dte(expiry, now)

            def modeled_quotes(keys: set[Strike]) -> dict[Strike, Quote]:
                result: dict[Strike, Quote] = {}
                if not math.isfinite(iv) or iv <= 0:
                    return result
                for key in keys:
                    mark = black_76_price(row.close, key[1], dte, iv, opt_type=key[0])
                    result[key] = Quote(max(0.05, mark - args.half_spread), mark + args.half_spread,
                                        study.quantity, study.quantity)
                return result

            study.step(now, row.close, strike, shorts, width, modeled_quotes)
        results.append({"date": session.isoformat(), "variants": study.result()})
    return results


def book_quote(payload: dict, now: datetime) -> Quote | None:
    timestamp = payload.get("timestamp")
    if not isinstance(timestamp, datetime):
        return None
    timestamp = (timestamp.replace(tzinfo=IST) if timestamp.tzinfo is None else timestamp.astimezone(IST))
    if not -2 <= (now - timestamp).total_seconds() <= 15:
        return None
    depth = payload.get("depth") or {}
    if not depth.get("buy") or not depth.get("sell"):
        return None
    bid, ask = depth["buy"][0], depth["sell"][0]
    return Quote(float(bid["price"]), float(ask["price"]), int(bid["quantity"]), int(ask["quantity"]))


def run_kite(args: argparse.Namespace) -> list[dict]:
    now = datetime.now(IST)
    if not is_market_open(now)[0] or now.time() >= FIRST_ORB:
        raise ValueError("Start the Kite paper study during the regular session, before 09:50 IST.")
    session = now.date()
    if event_day_name(session):
        raise ValueError("Both baselines skip this scheduled event day.")
    kite = get_kite_client()
    instruments = kite.instruments("NFO")
    expiry = resolve_target_expiry(instruments, today_date=session)
    if expiry <= session:
        raise ValueError("No later NIFTY expiry is listed for this session.")
    contracts: dict[Strike, str] = {}
    lot_sizes: set[int] = set()
    for row in instruments:
        if row["name"] == "NIFTY" and row["instrument_type"] in ("CE", "PE") and str(row["expiry"])[:10] == expiry.isoformat():
            contracts[row["instrument_type"], int(row["strike"])] = f'NFO:{row["tradingsymbol"]}'
            lot_sizes.add(int(row["lot_size"]))
    if len(lot_sizes) != 1:
        raise ValueError("Could not establish a common lot size from the Kite instrument master.")

    study = RiskStudy(session, args.lots * lot_sizes.pop(), args.wing_width, args.morning_range,
                      args.risk_budget, args.orb_delta)
    atr = fetch_daily_atr(kite)
    last_bar = None
    strangle_observed = False
    last_poll: datetime | None = None
    coverage_complete = True
    while True:
        now = datetime.now(IST)
        if now.date() != session or now.time() >= LAST_SAMPLE:
            break
        if now.time() < FIRST_ORB:
            clock.sleep(2)
            continue
        bucket = now.replace(minute=now.minute // 5 * 5, second=0, microsecond=0)
        if (now - bucket).total_seconds() < 5:
            clock.sleep(2)
            continue
        if last_poll is None:
            coverage_complete = (now - datetime.combine(session, FIRST_ORB, IST)).total_seconds() <= 60
        elif (now - last_poll).total_seconds() > 60:
            coverage_complete = False
        strike = None
        shorts: tuple[Strike, ...] = ()
        width = None
        needs_signal = study.variants["orb_baseline"].status == "WAITING" and bucket.time() <= ORB_CUTOFF
        if bucket != last_bar and (needs_signal or bucket.time() == STRANGLE_ENTRY):
            bars = pd.DataFrame(kite.historical_data(NIFTY_INDEX_TOKEN, now - timedelta(days=10), now, "5minute"))
            if bars.empty:
                clock.sleep(5)
                continue
            bars["date"] = pd.to_datetime(bars["date"], utc=True).dt.tz_convert(IST)
            if bucket - FIVE_MINUTES not in set(bars["date"]):
                clock.sleep(5)
                continue
            strike = orb_strike(bars, bucket) if needs_signal else None
            if needs_signal and completed_opening(bars, session, 6).empty:
                coverage_complete = False
            if bucket.time() == STRANGLE_ENTRY:
                entry_spot = float(bars.loc[bars["date"] == bucket - FIVE_MINUTES, "close"].iloc[0])
                opening = completed_opening(bars, session, 9)
                strangle_observed = not opening.empty
                shorts, width = strangle_entry(opening, entry_spot, atr)
            last_bar = bucket

        spot = float(kite.ltp(["NSE:NIFTY 50"]).get("NSE:NIFTY 50", {}).get("last_price", 0))
        if not math.isfinite(spot) or spot <= 0:
            coverage_complete = False
            spot = 0.0

        def kite_quotes(keys: set[Strike]) -> dict[Strike, Quote]:
            symbols = {key: contracts[key] for key in keys if key in contracts}
            if not symbols:
                return {}
            raw = kite.quote(list(symbols.values()))
            sampled = datetime.now(IST)
            return {key: quote for key, symbol in symbols.items()
                    if (quote := book_quote(raw.get(symbol, {}), sampled)) is not None}

        study.step(now, spot, strike, shorts, width, kite_quotes)
        last_poll = now
        if now.time() >= EXIT and all(v.status != "OPEN" for v in study.variants.values()):
            break
        clock.sleep(5)
    return [{"date": session.isoformat(), "coverage_complete": coverage_complete and strangle_observed,
             "variants": study.result()}]


def report(results: list[dict]) -> None:
    complete = [row for row in results if row.get("coverage_complete", True)
                and all(v["net_pnl"] is not None for v in row["variants"].values())]
    print(f"{len(complete)} comparable sessions; {len(results) - len(complete)} incomplete")
    if not complete:
        return
    stats = []
    for name in complete[0]["variants"]:
        variants = [row["variants"][name] for row in complete]
        pnl = pd.Series([v["net_pnl"] for v in variants])
        equity = pd.concat([pd.Series([0.0]), pnl], ignore_index=True).cumsum()
        traded = sum(v["status"] == "CLOSED" for v in variants)
        payoff = max((v["max_payoff_loss"] or 0 for v in variants if v["status"] == "CLOSED"), default=0)
        wins = 100 * pnl.gt(0).sum() / traded if traded else 0.0
        stats.append([name, traded, sum(v["rolled"] for v in variants), wins, pnl.sum(), pnl.min(),
                      (equity - equity.cummax()).min(), payoff or "—"])
    print(tabulate(stats, headers=["Variant", "Traded", "Rolls", "Win %", "Net Rs", "Worst day Rs", "Drawdown Rs",
                                    "Largest expiry payoff loss Rs"], floatfmt=",.0f"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kite", action="store_true", help="Follow today's session using live quotes and paper fills")
    parser.add_argument("--cache", type=Path, default=Path("data/nifty_vix_5m.parquet"))
    parser.add_argument("--start", type=date.fromisoformat, default=date(2025, 12, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2026, 11, 30))
    parser.add_argument("--lots", type=int, default=1)
    parser.add_argument("--wing-width", type=int, default=200)
    parser.add_argument("--morning-range", type=float, default=0.60)
    parser.add_argument("--orb-delta", type=float, default=0.20, help="Absolute delta target for the delta spread")
    parser.add_argument("--half-spread", type=float, default=0.50, help="Synthetic half spread in cached mode")
    parser.add_argument("--risk-budget", type=float, help="Optional rupee expiry-payoff limit per hedged position")
    parser.add_argument("--output", type=Path, help="Optional session-level JSON output")
    args = parser.parse_args()
    if args.lots <= 0 or args.wing_width <= 0 or args.wing_width % 50:
        parser.error("lots must be positive and wing width must be a positive multiple of 50")
    if not math.isfinite(args.half_spread) or args.half_spread < 0:
        parser.error("half spread must be finite and nonnegative")
    if not math.isfinite(args.morning_range) or args.morning_range <= 0:
        parser.error("morning range must be finite and positive")
    if not 0 < args.orb_delta < 1:
        parser.error("ORB delta must be between zero and one")
    if args.risk_budget is not None and (not math.isfinite(args.risk_budget) or args.risk_budget <= 0):
        parser.error("risk budget must be finite and positive")
    if not args.kite and not date(2025, 9, 1) <= args.start <= args.end:
        parser.error("cached replay requires 2025-09-01 <= start <= end")
    try:
        results = run_kite(args) if args.kite else run_cached(args)
    except ValueError as exc:
        parser.error(str(exc))
    print("Kite paper fills at top of book" if args.kite else "Cached marks: synthetic Black-76 and India VIX")
    report(results)
    if args.output is not None:
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
