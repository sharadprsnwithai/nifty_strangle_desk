---
name: trading-code-review
description: Review live trading desk fixes involving partial fills, order retries, broker reconciliation, and spread recovery.
---

Trace the changed desk entry point through the broker response, persisted state, and next poll or restart. Verify behavior with simulated broker responses.

- Account for cumulative fills across all order IDs. A timeout or lost acknowledgement leaves an order unresolved. Confirm the prior order is terminal before retrying the remaining quantity.
- Follow each leg independently through entry, rollback, and exit. A surviving leg must stay recorded and monitored until the broker confirms closure.
- For sliced orders, check that one completed slice cannot hide an unresolved sibling.
- For a fix, reproduce the reported sequence through the desk or order manager. Verify the regression test fails on the old behavior and passes after the fix when feasible.

Rank findings by severity. Include file locations, the triggering broker sequence, and its effect on exposure. Identify any recovery paths left unverified.
