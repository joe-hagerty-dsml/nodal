# Architecture

```
iso.py (adapters)  ->  features.py  ->  models/*  ->  ScenarioSet
                                             |
                                        backtest.py  ->  scores (filt.scoring)
```

Three boundaries carry the design:

1. **Adapters** isolate per-ISO quirks. Models never parse an ISO payload.
2. **`ScenarioSet`** (from `filt`) is the only thing models return, so a
   baseline and a deep model are interchangeable in the harness.
3. **`RollingOrigin`** owns the splits. Models cannot choose their own
   evaluation, which is how leakage usually enters.

## Scoring

Point error is reported but never ranked on. The leaderboard sorts by CRPS,
with pinball at 10/90 shown because dispatch and bidding care about tails far
more than about conditional means.
