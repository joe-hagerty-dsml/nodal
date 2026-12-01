# Roadmap

## v0.1 (scaffold)
- [x] Adapter protocol + reproducible synthetic source
- [x] Leakage-safe rolling-origin splits with embargo
- [x] Seasonal-naive baseline with bootstrap ensemble
- [x] CRPS / pinball evaluation loop

## v0.2 - make it real
- [ ] `gridstatus` adapters: ERCOT, CAISO, MISO, PJM, SPP
- [ ] Load, net-load, and outage features
- [ ] Regime-switching model on `filt.markov`
- [ ] Mean-reverting jump diffusion with EVT-calibrated spike tails
- [ ] LightGBM and N-HiTS baselines

## v0.3 - publish the standard
- [ ] Reproducible leaderboard (one command, cached data)
- [ ] Write-up: where each method wins, by ISO and by hour class
- [ ] Scenario export consumed directly by `arb`
