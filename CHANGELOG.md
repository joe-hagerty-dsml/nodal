# Changelog

All notable changes to `nodal` are recorded here, following
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `n_jobs` on `evaluate`, distributing independent folds across processes.

## [0.1.0]

### Added
- ISO adapter protocol with a reproducible synthetic price source.
- Leakage-safe rolling-origin splitter with explicit embargo.
- Seasonal-naive baseline emitting bootstrap ensembles.
- CRPS and pinball evaluation loop built on `filt.scoring`.

