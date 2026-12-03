# RBR Desk

The RBR (09:30 Range Break + Reversal) desk follows the NIFTY 5-minute spot rules and sends manual-action Telegram alerts. It is alert-only and does not place broker orders.

## Rules

- Ignore the 09:15 candle. Finalize the opening range at 09:30 from the 09:20 and 09:25 candles.
- After 09:30, a completed 5-minute close above the range high signals a short PE; a close below the range low signals a short CE.
- Alert for the next candle's opening entry. If the desk detects the signal after that candle has started, it records a missed entry and does not chase it.
- Monitor the index spot quote against the opposite range boundary. A first stop alert closes the current leg and signals one reversal. A second stop ends the session.
- Close an open alert position at the configured 15:15 or 15:25 cutoff.
- Choose the nearest quoted valid ATM strike. With `--use-hedge`, require a matching far OTM option with a live quote closest to Rs 20; alert to buy it and alert to close it with the short leg.

## Run

```powershell
uv run python scripts/run_rbr_desk.py --underlying NIFTY --lots 1
```

Optional settings:

```powershell
uv run python scripts/run_rbr_desk.py --skip-0-1-dte --use-hedge --exit-time 15:25
```

The desk needs a valid Kite session and NFO instrument master. Telegram credentials enable delivery; without them, alerts are written to the application log. It persists daily state to `data/rbr_state.json` by default and rejects same-day restarts with changed settings if the entry has already been consumed.

Option LTPs in alerts are indicative quotes, not fills. Spot stop detection is based on the configured quote polling interval; a transient touch between polls can be missed. The next-candle entry alert is sent shortly after the candle starts, so manual execution may differ from the backtest's exact open fill.
