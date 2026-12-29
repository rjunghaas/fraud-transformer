import numpy as np
import pytest

from fraud.eval import bootstrap_ci, pr_auc


def _data(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.05).astype(int)
    return y, rng.random(n) + 0.5 * y


def test_interval_brackets_point_and_is_reproducible():
    y, s = _data()
    a = bootstrap_ci(pr_auc, y, s, n_boot=200, seed=3)
    assert a.lo <= a.point <= a.hi
    assert a == bootstrap_ci(pr_auc, y, s, n_boot=200, seed=3)
    assert a.n_degenerate == 0


def test_row_resampling_keeps_class_balance():
    y, s = _data()
    seen = []
    bootstrap_ci(lambda yy, ss: seen.append((len(yy), yy.sum())) or 0.0, y, s, n_boot=20)
    assert set(seen) == {(len(y), y.sum())}


def test_groups_are_resampled_whole():
    groups = np.repeat(["a", "b", "c", "d", "e"], [1, 2, 3, 4, 5])
    y = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    ids = np.arange(len(y), dtype=float)
    order = np.random.default_rng(0).permutation(len(y))  # groups not contiguous

    def check(yy, ss):
        rows = ss.astype(int)
        for g in np.unique(groups):
            counts = np.bincount(rows, minlength=len(y))[groups == g]
            assert len(set(counts)) == 1  # every row of a group drawn equally often
        return 0.0

    bootstrap_ci(check, y[order], ids[order], n_boot=50, groups=groups[order])


def test_correlated_groups_widen_the_interval():
    rng = np.random.default_rng(5)
    groups = np.repeat(np.arange(60), 50)
    hard = rng.random(60) < 0.5  # whole cards are easy or hard
    y = np.tile(np.r_[np.ones(5), np.zeros(45)], 60).astype(int)
    s = rng.random(len(y)) + y * np.where(hard[groups], 0.1, 0.9)
    by_row = bootstrap_ci(pr_auc, y, s, n_boot=300)
    by_card = bootstrap_ci(pr_auc, y, s, n_boot=300, groups=groups)
    assert by_card.hi - by_card.lo > by_row.hi - by_row.lo


def test_no_positives_raises():
    with pytest.raises(ValueError):
        bootstrap_ci(pr_auc, [0, 0], [0.1, 0.2], n_boot=5)
