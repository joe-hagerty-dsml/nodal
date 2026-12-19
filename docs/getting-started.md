# Getting started

A scored, leakage-safe price backtest in five minutes.

## Install

```bash
pip install git+https://github.com/joe-hagerty-dsml/nodal.git
```

Development:

```bash
git clone https://github.com/joe-hagerty-dsml/nodal.git
cd nodal && python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" && pytest -q
```

Requires Python 3.11+, NumPy and [`filt`](https://github.com/joe-hagerty-dsml/filt).

## Your first backtest

```python
from nodal.backtest import RollingOrigin, evaluate
from nodal.iso import load_prices
from nodal.models.baselines import SeasonalNaive

index, prices = load_prices("ERCOT", "HB_HOUSTON", "2026-01-01", "2026-04-01")

scores = evaluate(
    prices,
    SeasonalNaive(season=168),                 # last week, same hour
    RollingOrigin(horizon=24, initial=336),    # day-ahead, 2 weeks minimum history
    index,
    n_scenarios=200,
)
print(scores)
# {'n_folds': 76, 'crps': 10.09, 'pinball_10': 4.3, 'pinball_90': 4.45}
```

**Read CRPS first.** It is in USD/MWh, proper, and rewards a sharp
distribution rather than just an accurate center. Pinball at 10/90 exposes
the tails, which is where dispatch and bidding decisions actually live.

> The default source is synthetic but realistic — diurnal shape, weekly
> seasonality, mean reversion and a thin tail of scarcity spikes that decay
> rather than vanish — so the quickstart runs without network access. It is
> **seeded per source, not per ISO**, so every ISO returns the same series
> here; the ISO argument is validated and carried through, and becomes
> meaningful under `MktSource`, which fetches real prices through `mkt`:
>
> ```python
> from nodal.iso import MktSource
> index, prices = MktSource().hourly(
>     "CAISO", "TH_NP15_GEN-APND", "2024-01-01", "2026-01-01")
> ```
>
> CAISO and ERCOT go to `mkt`'s hand-rolled loaders; MISO, PJM and SPP go
> through its `gridstatus` wrapper, which needs `pip install 'mkt[grid]'`.

## The three things the harness guarantees

```python
from nodal.backtest import RollingOrigin

splitter = RollingOrigin(horizon=24, initial=336, step=24, embargo=12)
for fold in splitter.split(len(prices)):
    assert fold.train.stop <= fold.test.start      # no peeking, ever
```

1. **Models never choose their own splits.** The splitter owns them.
2. **Every model returns a `ScenarioSet`**, so a baseline and a deep model are
   interchangeable in the harness.
3. **Ranking is by CRPS**, never by a point error metric.

## Writing a model

Any object with `fit` and `predict` works:

```python
import numpy as np
from filt import ScenarioSet

class MyModel:
    def fit(self, y):
        self.level_ = float(np.mean(y[-168:]))
        self.scale_ = float(np.std(y[-168:]))
        return self

    def predict(self, horizon, index, n_scenarios=100):
        rng = np.random.default_rng(0)
        draws = rng.normal(self.level_, self.scale_, (n_scenarios, horizon))
        return ScenarioSet(draws, index, "USD/MWh", {"model": "my_model"})

print(evaluate(prices, MyModel(), RollingOrigin(24, 336), index))
```

If it beats `SeasonalNaive` on CRPS, it has earned its complexity.

## Parallel evaluation

```python
scores = evaluate(prices, MyModel(), RollingOrigin(24, 336), index, n_jobs=8)
```

Folds are independent once splits are fixed. The default is serial because for
cheap baselines a process pool costs more than it saves; the gain appears when
fitting dominates.

## Where to go next

| If you want to… | Read |
|---|---|
| Use the full API | [User guide](user-guide.md) |
| Check the models and evaluation design | [Mathematical reference](theory.md) |
| Understand the structure | [Architecture](ARCHITECTURE.md) |
| Verify behavior yourself | [User acceptance tests](uat.md) |
