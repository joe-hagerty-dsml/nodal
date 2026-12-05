# Changelog

All notable changes to `nodal` are recorded here, following
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0]

### Added
- **`MeanRevertingJumpDiffusion`** - the standard structural model for power
  prices, and standard because it is the simplest process that reproduces all
  three things a price series does: it reverts to a level, it jumps, and the
  jumps revert too. Jumps are classified on a robust (median absolute
  deviation) scale before the diffusion is fitted, with a refractory window so
  a spike's reversion is not counted as a second jump in the opposite
  direction.
- **`RegimeSwitchingAR`** - a two-state Markov switching model over
  `filt.markov`, with a probability-weighted AR(1) inside each regime and
  forward-sampled regime paths. `regime_probability` is *filtered*, not
  smoothed, so it conditions only on the past and can be used in a backtest
  without leaking.
- **`run_leaderboard`** - every model scored on identical folds from one
  splitter instance, ranked by CRPS, with coverage reported beside it. A model
  that raises is recorded as a failure rather than stopping the board.
- `n_jobs` on `evaluate`, distributing independent folds across processes.

### Measured
On three months of ERCOT HB_HOUSTON, day-ahead horizon, two weeks of warm-up:

| model | CRPS | skill | 80% coverage |
|---|---|---|---|
| regime switching | 6.07 | +39.8% | 70.4% |
| jump diffusion | 6.87 | +31.9% | 79.8% |
| seasonal naive | 10.09 | reference | 43.2% |

The baseline's nominal 80% interval covers 43.2% of outcomes, which is the
more useful of the two columns: a bootstrap around a seasonal mean has no
representation of scarcity, so it is not merely less accurate but wrong about
its own uncertainty.

## [0.1.0]

### Added
- ISO adapter protocol with a reproducible synthetic price source.
- Leakage-safe rolling-origin splitter with explicit embargo.
- Seasonal-naive baseline emitting bootstrap ensembles.
- CRPS and pinball evaluation loop built on `filt.scoring`.

