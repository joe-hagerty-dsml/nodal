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
| [`hzrd`](https://github.com/joe-hagerty-dsml/hzrd) | physics-first spatio-temporal hazard modelling |
| [`rsk`](https://github.com/joe-hagerty-dsml/rsk) | actuarial risk, capital and allocation for energy assets |

## License

MIT — see [LICENSE](LICENSE).
