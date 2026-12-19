# Roadmap

## v0.1 (scaffold)
- [x] Adapter protocol + reproducible synthetic source
- [x] Leakage-safe rolling-origin splits with embargo
- [x] Seasonal-naive baseline with bootstrap ensemble
- [x] CRPS / pinball evaluation loop

## v0.2 - structural models and a board to rank them on
- [x] Regime-switching model on `filt.markov`, with a filtered regime
      probability that is safe to use inside a backtest
- [x] Mean-reverting jump diffusion, with jumps classified on a robust scale
      and a refractory window so a spike's reversion is not double-counted
- [x] `run_leaderboard`: every model on identical folds, ranked by CRPS, with
      coverage reported beside it
- [x] `n_jobs` on `evaluate`, distributing folds across processes

## v0.3 - real data (current)
- [x] `MktSource`: real prices through `mkt`, which owns the fetch, the cache
      and the normalization. CAISO and ERCOT via its hand-rolled loaders,
      MISO/PJM/SPP via its `gridstatus` wrapper. Refuses an incomplete span by
      default, because a `nan` price becomes a `nan` forecast and the
      leaderboard records that as a score rather than a failure
- [x] Four claims this package made about itself, tested against two settled
      years of CAISO day-ahead at three nodes. Three were wrong:
  - `drop_reversions` now defaults to `False`. Withholding the post-jump
    reversion from the AR(1) biased the half-life long by six to eleven times;
    corrected, these nodes read 5.6-9.1 h, which is the single-digit figure the
    documentation had predicted all along
  - `summary()` reports `volatile_state`. States are ordered by mean, which
    says nothing about volatility, and at two of three nodes the volatile
    regime is the *cheaper* state - the midday solar collapse, not scarcity
  - `SyntheticSource` spikes now enter the mean-reverting state instead of
    being added to the price after it. They used to be one-period outliers:
    the exact alternative `jump_diffusion` opens by arguing is useless
  - "Price jumps are overwhelmingly upward" is not true here at any threshold
    tested. The docstring's claim is unchanged pending a market where it holds
- [ ] Load, net-load, and outage features
- [ ] LightGBM and distributional neural baselines
- [ ] EVT-calibrated spike tails on the jump component, so the upper tail is
      fitted rather than inherited from the exponential
- [ ] Write-up: where each method wins, by ISO and by hour class
- [ ] Scenario export consumed directly by `arb`

## Deliberately not planned

- **Ranking on MAE or RMSE.** A point error is indifferent to the spread a
  dispatch decision consumes, and every model here emits a distribution.
- **A smoothed regime probability in the public API.** It looks better on a
  chart and conditions on the future, which makes it unusable for the two
  things the probability is for.
