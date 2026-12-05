# Roadmap

## v0.1 (scaffold)
- [x] Adapter protocol + reproducible synthetic source
- [x] Leakage-safe rolling-origin splits with embargo
- [x] Seasonal-naive baseline with bootstrap ensemble
- [x] CRPS / pinball evaluation loop

## v0.2 - structural models and a board to rank them on (current)
- [x] Regime-switching model on `filt.markov`, with a filtered regime
      probability that is safe to use inside a backtest
- [x] Mean-reverting jump diffusion, with jumps classified on a robust scale
      and a refractory window so a spike's reversion is not double-counted
- [x] `run_leaderboard`: every model on identical folds, ranked by CRPS, with
      coverage reported beside it
- [x] `n_jobs` on `evaluate`, distributing folds across processes

## v0.3 - real data
- [ ] `gridstatus` adapters: ERCOT, CAISO, MISO, PJM, SPP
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
