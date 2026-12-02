# User acceptance testing

UAT here means: *can a competent user, reading only the documentation, reach
the documented outcome?* Each scenario below states the goal, the steps, and
the observable acceptance criterion. Every one is backed by an automated test
so the document cannot quietly go stale.

## How to run the acceptance suite

```bash
pip install -e ".[dev]"
pytest -q
```

Scenario coverage is traced to tests in the table's final column.

## Scenarios

| ID | Goal | Steps | Acceptance criterion | Traced to |
|---|---|---|---|---|
| UAT-01 | Load a price history | `load_prices` with an ISO and node | Returns aligned timestamps and prices; unknown ISO rejected | `tests/test_models.py` |
| UAT-02 | Produce a probabilistic forecast | Fit `SeasonalNaive`, call `.predict()` | Returns a `ScenarioSet` with the requested horizon | `tests/test_models.py` |
| UAT-03 | Evaluate without leakage | `RollingOrigin.split` | No fold's training window reaches past its test window | `tests/test_backtest.py` |
| UAT-04 | Apply an embargo | `RollingOrigin(embargo=k)` | Exactly k periods separate train and test in every fold | `tests/test_backtest.py` |
| UAT-05 | Score a model end to end | `evaluate(...)` | Returns CRPS and pinball at 10/90 over all folds | `tests/test_models.py` |
| UAT-06 | Parallelize evaluation | `evaluate(..., n_jobs=4)` | Scores identical to serial execution | `tests/test_models.py` |

## Exit criteria for a release

- [ ] Every scenario above passes on a clean checkout
- [ ] Every scenario's traced test passes on Python 3.11 and 3.12
- [ ] The quickstart in `README.md` runs end to end without edits
- [ ] Example scripts and notebooks execute top to bottom
- [ ] No scenario depends on network access, credentials, or a GPU

## Defect classification

| Severity | Definition | Response |
|---|---|---|
| S1 | Produces a wrong number without error | Fix before any other work; add a regression test naming the wrong value |
| S2 | Documented workflow fails | Fix in the next patch release |
| S3 | Confusing API or documentation gap | Scheduled |
| S4 | Cosmetic | Backlog |

S1 is separated from the rest deliberately: in numerical software, the
dangerous failure is the one that returns a plausible answer.
