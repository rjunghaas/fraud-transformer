import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from fraud.eval import pr_auc, precision_at_k, precision_ceiling, recall_at_precision

# Ranked: 1, 0, 1, 0, 0, 1
Y = [1, 0, 1, 0, 0, 1]
S = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]


def test_pr_auc_matches_hand_calculation_and_sklearn():
    # Precision at each positive: 1/1, 2/3, 3/6.
    assert pr_auc(Y, S) == pytest.approx((1 + 2 / 3 + 0.5) / 3)
    rng = np.random.default_rng(1)
    y, s = rng.integers(0, 2, 500), rng.random(500)
    assert pr_auc(y, s) == pytest.approx(average_precision_score(y, s))


def test_recall_at_precision():
    r = recall_at_precision(Y, S, 0.6)
    assert (r.recall, r.threshold, r.reachable) == (pytest.approx(2 / 3), 0.7, True)
    assert r.precision == pytest.approx(2 / 3)


def test_unreachable_target():
    r = recall_at_precision([0, 1], [0.9, 0.1], 0.9)
    assert r == (0.0, float("inf"), 0.0, False)


def test_precision_at_k():
    assert precision_at_k(Y, S, 3) == pytest.approx(2 / 3)
    assert precision_at_k(Y, S, 100) == pytest.approx(0.5)  # only 6 rows


def test_precision_at_k_breaks_ties_against_the_model():
    y, s = [1, 0, 0, 1], [0.5, 0.5, 0.5, 0.9]
    assert precision_at_k(y, s, 2) == 0.5
    assert precision_at_k(y[::-1], s[::-1], 2) == 0.5  # row order is irrelevant


def test_precision_ceiling():
    y = [1] * 22 + [0] * 1000
    assert precision_ceiling(y, 100) == pytest.approx(0.22)
    assert precision_ceiling(y, 10) == 1.0


@pytest.mark.parametrize(
    "y, s", [([0, 0], [0.1, 0.2]), ([0, 2], [0.1, 0.2]), ([0, 1], [0.1, np.nan]), ([0, 1], [0.1])]
)
def test_bad_input_raises(y, s):
    with pytest.raises(ValueError):
        pr_auc(y, s)
