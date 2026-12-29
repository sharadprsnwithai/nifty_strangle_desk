"""Fetch NIFTY 50 and INDIA VIX 5-minute candles from Kite and merge them.

Usage:
    python scripts/fetch_nifty_vix_5m.py [--start 2023-11-01] [--end YYYY-MM-DD]

Writes data/nifty_vix_5m.parquet with columns date, open, high, low, close, volume, vix.
"""
import argparse
import os
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.abspath("."))
from kite import get_kite_client  # noqa: E402
from kite.client import is_token_error  # noqa: E402

NIFTY_TOKEN = 256265
VIX_TOKEN = 264969
CHUNK_DAYS = 90  # Kite allows up to 100 days per 5-minute request
OUT = Path("data/nifty_vix_5m.parquet")


def fetch(kite, token: int, start: date, end: date) -> pd.DataFrame:
    rows, cur = [], start
    while cur <= end:
        chunk_end = min(cur + timedelta(days=CHUNK_DAYS), end)
        for attempt in range(3):
            try:
                rows.extend(kite.historical_data(token, cur, chunk_end, "5minute"))
                break
            except Exception as exc:
                if is_token_error(exc):
                    raise
                print(f"  retry {attempt + 1}: {exc}")
                time.sleep(1.5 * (attempt + 1))
        time.sleep(0.35)
        cur = chunk_end + timedelta(days=1)
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df.drop_duplicates("date").sort_values("date").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-11-01")
    ap.add_argument("--end", default=date.today().isoformat())
    args = ap.parse_args()
    start = datetime.strptime(args.start, "%Y-%m-%d").date()
    end = datetime.strptime(args.end, "%Y-%m-%d").date()
    kite = get_kite_client()
    nifty = fetch(kite, NIFTY_TOKEN, start, end)
    vix = fetch(kite, VIX_TOKEN, start, end)[["date", "close"]].rename(columns={"close": "vix"})
    df = nifty.merge(vix, on="date", how="left")
    missing = int(df["vix"].isna().sum())
    df["vix"] = df.groupby(df["date"].dt.date)["vix"].transform(lambda s: s.ffill().bfill())
    df = df.dropna(subset=["vix"])
    df.to_parquet(OUT, index=False)
    print(f"NIFTY bars {len(nifty)}, VIX bars {len(vix)}, filled {missing} missing VIX values")
    print(f"Saved {len(df)} bars {df['date'].min()} -> {df['date'].max()} to {OUT}")


if __name__ == "__main__":
    main()
