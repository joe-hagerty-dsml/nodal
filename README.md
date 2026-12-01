# nodal

**Probabilistic day-ahead price forecasting across ERCOT, CAISO, MISO, PJM, and SPP - with an evaluation harness that makes leakage hard.**

Most published price-forecasting results are not comparable: different splits,
different ISOs, different error metrics, and frequently a quiet look at the future.

`nodal` fixes the evaluation first and the models second. Every model returns an
ensemble, every ensemble is scored with CRPS and pinball loss, and every split
comes from a rolling-origin splitter with an explicit embargo.

## Status

**v0.1 scaffold.** Adapter protocol, reproducible synthetic price source, leakage-safe splits, seasonal-naive baseline, and the scoring loop are implemented. Live ISO adapters and the headline models are next.

## Install

```bash
git clone https://github.com/joe-hagerty-dsml/nodal.git
cd nodal
pip install -e ".[dev]"
```

## Quickstart

```python
from nodal.backtest import RollingOrigin, evaluate
from nodal.iso import load_prices
from nodal.models.baselines import SeasonalNaive

index, prices = load_prices("ERCOT", "HB_HOUSTON", "2026-01-01", "2026-04-01")
scores = evaluate(prices, SeasonalNaive(), RollingOrigin(horizon=24, initial=336),
                  index, n_scenarios=200)
print(scores)  # {'n_folds': ..., 'crps': ..., 'pinball_10': ..., 'pinball_90': ...}
```

## Design

Three boundaries: ISO adapters, the `ScenarioSet` return type, and a splitter models cannot override. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md). Next: `gridstatus` adapters, regime-switching and jump-diffusion models, a reproducible leaderboard.

## Suite

Part of a four-repo stack: [`filt`](https://github.com/joe-hagerty-dsml/filt) (methods core) ->
[`nodal`](https://github.com/joe-hagerty-dsml/nodal) (price forecasting) /
[`firm`](https://github.com/joe-hagerty-dsml/firm) (generation forecasting) ->
[`arb`](https://github.com/joe-hagerty-dsml/arb) (storage dispatch).

## License

MIT - see [LICENSE](LICENSE).
