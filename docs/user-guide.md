# User guide

Every public API in `nodal`. Evaluation design and model theory are in
[theory.md](theory.md).

---

## 1. Price sources

```python
from nodal.iso import ISOS, SyntheticSource, load_prices

ISOS      # ('ERCOT', 'CAISO', 'MISO', 'PJM', 'SPP')
index, prices = load_prices("PJM", "WESTERN HUB", "2026-01-01", "2026-04-01")
index, prices = load_prices("ERCOT", "HB_HOUSTON", "2026-01-01", "2026-04-01",
                            source=SyntheticSource(seed=7, spike_rate=0.01))
```

`PriceSource` is a protocol — anything with
`hourly(iso, node, start, end) -> (timestamps, prices)` qualifies. Live
adapters wrapping `gridstatus` arrive in v0.2; the synthetic source exists so
tests and examples never touch the network, and it reproduces the features
that matter: diurnal shape, weekly seasonality, Ornstein–Uhlenbeck mean
reversion and Poisson spikes.

An unknown ISO raises rather than silently returning something.

---

## 2. Features

```python
from nodal.features import calendar_features, lagged

f = calendar_features(index)
f["hour"], f["dow"], f["hour_sin"], f["hour_cos"], f["is_weekend"]

X = lagged(prices, lags=[24, 48, 168])    # rows before the longest lag are NaN
```

`lagged` **rejects non-positive lags**. A lag of zero or less is a look-ahead,
and the cheapest place to catch that is at construction.

---

## 3. Models

```python
from nodal.models.baselines import SeasonalNaive

model = SeasonalNaive(season=168).fit(prices)
fc = model.predict(horizon=24, index=index[-24:], n_scenarios=200)
fc.values      # (200, 24)
fc.quantile([0.1, 0.9])
```

With `n_scenarios=1` the forecast is the seasonal path itself; above that,
residuals are bootstrapped to form an ensemble. Any object implementing
`fit(y)` and `predict(horizon, index, **kw) -> ScenarioSet` is a model as far
as the harness is concerned.

---

## 4. Splitting

```python
from nodal.backtest import RollingOrigin

splitter = RollingOrigin(horizon=24, initial=336, step=24, embargo=0)
splitter.n_folds(len(prices))
for fold in splitter.split(len(prices)):
    train, test = prices[fold.train], prices[fold.test]
```

| Parameter | Meaning |
|---|---|
| `horizon` | periods forecast per fold (24 for day-ahead hourly) |
| `initial` | minimum training length before the first fold |
| `step` | advance between origins; defaults to `horizon` (non-overlapping) |
| `embargo` | periods discarded between train and test |

Use an embargo when features include rolling statistics whose windows would
otherwise straddle the boundary.

---

## 5. Evaluation

```python
from nodal.backtest import evaluate

scores = evaluate(prices, model, splitter, index, n_jobs=1, n_scenarios=200)
# {'n_folds': ..., 'crps': ..., 'pinball_10': ..., 'pinball_90': ...}
```

Extra keyword arguments pass through to `model.predict`. `n_jobs > 1`
distributes folds across processes via `filt.parallel`; the model is deep-copied
per fold, so a stateful model cannot leak fitted state between folds.

### Comparing models

```python
results = {
    name: evaluate(prices, m, splitter, index, n_scenarios=200)
    for name, m in {"naive": SeasonalNaive(), "mine": MyModel()}.items()
}
skill = 1 - results["mine"]["crps"] / results["naive"]["crps"]
print(f"skill score vs seasonal naive: {skill:+.1%}")
```

---

## 6. Accelerators

Scoring runs through `filt`, so its backends apply:

```python
from filt import backend as bk
bk.set_backend("cupy")        # large ensembles score on the GPU
```

CRPS uses the $O(S\log S)$ order-statistic form by default — 65–688× faster
than the pairwise double sum, and verified against it.

---

## Common pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| Implausibly good scores | Leakage | Let `RollingOrigin` own the splits; check feature lags ≥ horizon |
| `ValueError: no folds produced` | `initial + horizon` exceeds the series | Shorten `initial` or lengthen the series |
| Model beats the baseline on MAE but not CRPS | Sharpness is wrong, centre is fine | Calibrate the spread, not the mean |
| Parallel evaluation no faster | Cheap model; pool overhead dominates | Keep `n_jobs=1` until fitting dominates |
