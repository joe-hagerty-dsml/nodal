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

### 3.1 Mean-reverting jump diffusion

```python
from nodal.models.jump_diffusion import MeanRevertingJumpDiffusion

model = MeanRevertingJumpDiffusion(jump_threshold=3.0, seasonal=True).fit(prices, index)
model.summary()
```

```
alpha 0.181   half_life_hours 3.82   sigma 3.09
lambda_hourly 0.0065   jumps_per_day 0.156   jump_scale 328.3   upward_share 0.71
```

Report `half_life_hours` rather than `alpha`: it is the number to sanity check
against the market, and single-digit hours is what a spiky nodal market should
give.

| Parameter | What it controls |
|---|---|
| `jump_threshold` | robust standard deviations a one-step change must exceed to count as a jump. Three is conventional; lower values absorb ordinary volatility into the jump component and leave the diffusion implausibly calm |
| `reversion_window` | periods after a jump during which a second large move is treated as reversion, not as a new jump |
| `seasonal` | remove an hour-of-week profile before fitting. **Leave this on** |

Two details that are easy to get wrong and that this implementation handles:

- **Fitting on raw prices measures the diurnal cycle as if it were mean
  reversion**, and reports a half-life of a few hours for every market on
  earth. `seasonal=True` removes an hour-of-week profile first, using medians
  so the profile is not itself dragged by spikes.
- **A spike produces two large differences**, the jump and the reversion one
  step later. Counting both doubles the estimated intensity and cancels the
  sign, so a market whose spikes are overwhelmingly upward is reported as
  symmetric — and the simulated paths then put mass on negative spikes that
  do not occur. The refractory window is what prevents it; `upward_share` is
  the diagnostic to check (0.71 above, not 0.5).

### 3.2 Regime switching

```python
from nodal.models.regime import RegimeSwitchingAR

model = RegimeSwitchingAR().fit(prices, index)
p_stressed = model.regime_probability(prices, index)     # filtered, not smoothed
```

A two-state Markov switching model over `filt.markov`, with a
probability-weighted AR(1) inside each regime and forward-sampled regime paths
at prediction time.

`regime_probability` is **filtered**: it conditions only on the past, so it
can be produced in real time and used inside a backtest without leaking. The
smoothed version would look better on a chart and would be unusable for either
purpose.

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

## 7. The leaderboard

```python
from nodal import run_leaderboard

board = run_leaderboard(
    prices, index,
    {"naive": SeasonalNaive(season=168), "jd": MeanRevertingJumpDiffusion()},
    RollingOrigin(horizon=24, initial=336),
    reference="naive",
    n_jobs=1,
)
print(board.table())
board.ranked()[0].name      # the winner
board.skill(board.ranked()[0])
```

Two design choices are load-bearing:

- **Every model is scored on identical folds from one splitter instance.** The
  most common reason two published results disagree is that they were not
  computed on the same splits.
- **Ranking is by CRPS**, because it is proper and because point error is
  indifferent to the spread a dispatch decision consumes.

A model that raises is recorded as a failed `Entry` and sorted to the end
rather than stopping the board — one broken candidate should not cost you the
other nine.

Read `coverage_80` beside the CRPS column, always. A model can rank well on
CRPS while being badly overconfident, and the coverage column is what makes
that visible.

---

## Common pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| Implausibly good scores | Leakage | Let `RollingOrigin` own the splits; check feature lags ≥ horizon |
| `ValueError: no folds produced` | `initial + horizon` exceeds the series | Shorten `initial` or lengthen the series |
| Model beats the baseline on MAE but not CRPS | Sharpness is wrong, center is fine | Calibrate the spread, not the mean |
| Parallel evaluation no faster | Cheap model; pool overhead dominates | Keep `n_jobs=1` until fitting dominates |
| Jump diffusion reports a symmetric `jump_sign` | A spike's reversion counted as a second, opposite jump | Raise `reversion_window`; check `upward_share` |
| Half-life of a few hours in every market | Fitted on raw prices, so the diurnal cycle reads as mean reversion | Keep `seasonal=True` and pass `index` |
| Regime probability looks implausibly clean | Smoothed rather than filtered | `regime_probability` is filtered by design; do not substitute the smoothed series into a backtest |
| A model missing from the leaderboard table | It raised, and was recorded as a failure | Check `Entry.failed` on the unranked entries |
