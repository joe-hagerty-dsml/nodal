import numpy as np
import pytest

from nodal.backtest import RollingOrigin


def test_folds_never_see_the_future():
    ro = RollingOrigin(horizon=24, initial=168)
    for fold in ro.split(500):
        assert fold.train.stop <= fold.test.start


def test_embargo_is_respected():
    ro = RollingOrigin(horizon=24, initial=100, embargo=12)
    folds = list(ro.split(400))
    assert all(f.test.start - f.train.stop == 12 for f in folds)


def test_fold_count_and_bounds():
    ro = RollingOrigin(horizon=24, initial=168, step=24)
    folds = list(ro.split(168 + 24 * 5))
    assert len(folds) == 5 == ro.n_folds(168 + 24 * 5)
    assert folds[-1].test.stop <= 168 + 24 * 5


def test_rejects_bad_config():
    with pytest.raises(ValueError):
        list(RollingOrigin(horizon=0, initial=10).split(100))
