# nodal

**Probabilistic electricity price forecasting across ISOs, with an evaluation
harness that makes leakage hard.**

[![ci](https://github.com/joe-hagerty-dsml/nodal/actions/workflows/ci.yml/badge.svg)](https://github.com/joe-hagerty-dsml/nodal/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![license](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![code style](https://img.shields.io/badge/style-ruff-261230.svg)](https://github.com/astral-sh/ruff)

Most published price-forecasting results are not comparable: different ISOs,
periods, splits and metrics, and frequently an undisclosed look at the future.
`nodal` fixes the evaluation first and the models second.

## Install

```bash
pip install git+https://github.com/joe-hagerty-dsml/nodal.git
```

## Quickstart

```python
from nodal.backtest import RollingOrigin, evaluate
from nodal.iso import load_prices
from nodal.models.baselines import SeasonalNaive

index, prices = load_prices("ERCOT", "HB_HOUSTON", "2026-01-01", "2026-04-01")

scores = evaluate(
    prices,
    SeasonalNaive(season=168),
    RollingOrigin(horizon=24, initial=336),    # day-ahead, 2 weeks warm-up
    index,
    n_scenarios=200,
)
print(scores)   # {'n_folds': 76, 'crps': 10.09, 'pinball_10': 4.3, 'pinball_90': 4.45}
```

## The leaderboard

Every model, identical folds, ranked by CRPS. Three months of ERCOT
HB_HOUSTON at a day-ahead horizon:

```python
from nodal import run_leaderboard
from nodal.backtest import RollingOrigin
from nodal.iso import load_prices
from nodal.models.baselines import SeasonalNaive
from nodal.models.jump_diffusion import MeanRevertingJumpDiffusion
from nodal.models.regime import RegimeSwitchingAR

index, prices = load_prices("ERCOT", "HB_HOUSTON", "2026-01-01", "2026-04-01")
board = run_leaderboard(
    prices, index,
    {
        "seasonal naive": SeasonalNaive(season=168),
        "jump diffusion": MeanRevertingJumpDiffusion(),
        "regime switching": RegimeSwitchingAR(),
    },
    RollingOrigin(horizon=24, initial=336),
    reference="seasonal naive",
)
print(board.table())
```

```
model                  CRPS   skill     p10     p90      MAE   cov80
--------------------------------------------------------------------
regime switching      6.073  +39.8%   1.431   3.339    9.305  70.4%
jump diffusion        6.869  +31.9%   2.113   3.444    8.986  79.8%
seasonal naive       10.088     ref   4.298   4.446   12.943  43.2%
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/leaderboard-dark.svg">
  <img alt="Two panels. Left: CRPS by model, with regime switching lowest and seasonal naive the reference. Right: empirical coverage of the nominal eighty percent interval, with a dashed line at eighty; the baseline reaches only forty-three percent." src="docs/figures/leaderboard-light.svg">
</picture>

**Read the right-hand panel first.** The baseline's nominal 80% interval
covers 43.2% of outcomes. It is not merely less accurate than the structural
models — it is wrong about its own uncertainty, because a bootstrap around a
seasonal mean has no representation of scarcity at all. Jump diffusion lands
at 79.8%, close to nominal. Regime switching wins on CRPS and gives some of
that back, at 70.4%: sharper, and mildly overconfident.

## Why a structural model, and not a heavier one

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/price-structure-dark.svg">
  <img alt="Upper panel: three months of hourly prices on a symmetric-log axis, with a dozen spikes rising two orders of magnitude above the diurnal band. Lower panel: a ten-day zoom around the largest spike, with the filtered probability of the stressed regime shaded behind it, rising only at the two spikes." src="docs/figures/price-structure-light.svg">
</picture>

A power price reverts to a level, it jumps, and **the jumps revert too**. That
last property is what rules out the obvious alternative: a model with
heavy-tailed i.i.d. innovations can match the marginal distribution exactly
and still be useless, because it produces a $3,000/MWh hour followed by
another with the same probability as any other. Real scarcity decays within
hours — on this sample, a 3.8-hour half-life — and the dynamics, not the
marginals, are what a dispatch or bidding decision consumes.

The lower panel is the regime filter earning its place: it switches at the
spikes and nowhere else, having seen only the past at each point.

## What the harness guarantees

1. **Models never choose their own splits.** `RollingOrigin` owns them, with an
   explicit embargo option, and a test asserts no fold's training window
   reaches past its test window.
2. **Every model returns a `ScenarioSet`**, so a naive baseline and a deep
   model are interchangeable.
3. **Ranking is by CRPS**, with pinball at 10/90 for the tails. Point error is
   reported for familiarity and never ranked on.

Covered in [docs/theory.md](docs/theory.md), including the four routes by
which leakage enters a price backtest.

## Documentation

| Document | Covers |
|---|---|
| [Getting started](docs/getting-started.md) | Install, first backtest, reading the scores |
| [User guide](docs/user-guide.md) | Adapters, models, splits, scoring |
| [Mathematical reference](docs/theory.md) | Price processes and evaluation design |
| [Architecture](docs/ARCHITECTURE.md) | Module boundaries and design rationale |
| [Acceptance tests](docs/uat.md) | Scenarios traced to automated tests |
| [Development lifecycle](docs/sdlc.md) | Branching, verification, release policy |
| [Roadmap](docs/ROADMAP.md) | What is planned and in what order |
| [Contributing](CONTRIBUTING.md) | Development setup and the three gates |
| [Changelog](CHANGELOG.md) | Version history |

Runnable: [`01_price_backtesting.ipynb`](examples/notebooks/01_price_backtesting.ipynb)

## The suite

Four libraries that compose, plus two that feed them:

```
        filt ──────────────┬──────────────┐
   (numerics, backends)    │              │
                        nodal           firm
                   (price scenarios) (generation scenarios)
                           └──────┬───────┘
                                  ▼
                                 arb
                        (storage dispatch)

        hzrd ─────────────▶ rsk
   (hazard indices)    (asset & portfolio risk)
```

| Repository | Role |
|---|---|
| [`filt`](https://github.com/joe-hagerty-dsml/filt) | state-space filtering, scoring rules, tail estimation, array backends |
| [`nodal`](https://github.com/joe-hagerty-dsml/nodal) | multi-ISO price forecasting and benchmark harness |
| [`firm`](https://github.com/joe-hagerty-dsml/firm) | coherent probabilistic renewable generation forecasting |
| [`arb`](https://github.com/joe-hagerty-dsml/arb) | degradation-aware battery dispatch and capture-rate backtests |
| [`hzrd`](https://github.com/joe-hagerty-dsml/hzrd) | physics-first spatio-temporal hazard modeling |
| [`rsk`](https://github.com/joe-hagerty-dsml/rsk) | actuarial risk, capital and allocation for energy assets |

## License

MIT — see [LICENSE](LICENSE).
