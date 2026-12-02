# `nodal` documentation

**Probabilistic electricity price forecasting across ISOs, with an evaluation harness that makes leakage hard.**

| Document | What it covers |
|---|---|
| [Getting started](getting-started.md) | Install, first backtest, reading the scores |
| [User guide](user-guide.md) | Adapters, models, splits and scoring |
| [Mathematical reference](theory.md) | Price processes, scoring rules, backtest design |
| [User acceptance tests](uat.md) | Scenarios, criteria and traceability |
| [Development lifecycle](sdlc.md) | Branching, verification, release policy |
| [Architecture](ARCHITECTURE.md) | Module boundaries and design rationale |
| [Roadmap](ROADMAP.md) | What is planned and in what order |

## Conventions used throughout

- **Units are stated** on every physical quantity. Prices are USD/MWh, power
  is MW, energy is MWh, time is UTC.
- **Mathematics is given in full** where a result is not obvious, with a
  citation to the source rather than a hand wave.
- **Every number in the documentation is reproducible** by a script in the
  repository; none are quoted from memory.
