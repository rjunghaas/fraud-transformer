"""Point metrics for rare-positive binary classification."""

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import average_precision_score, precision_recall_curve

DEFAULT_K = 100  # alert budget, overridable per run


class RecallAtPrecision(NamedTuple):
    recall: float
    threshold: float  # alert when score >= threshold
    precision: float  # precision achieved at that threshold
    reachable: bool  # False when no threshold meets the target


def _validate(y_true: ArrayLike, y_score: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true)
    s = np.asarray(y_score, dtype=float)
    if y.ndim != 1 or s.ndim != 1 or len(y) != len(s):
        raise ValueError("y_true and y_score must be 1-D and the same length")
    if len(y) == 0:
        raise ValueError("y_true is empty")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y_true must contain only 0 and 1")
    if not np.isfinite(s).all():
        raise ValueError("y_score contains NaN or infinite values")
    return y.astype(int), s


def _require_positives(y: np.ndarray) -> None:
    if y.sum() == 0:
        raise ValueError("y_true has no positives, so the metric is undefined")


def pr_auc(y_true: ArrayLike, y_score: ArrayLike) -> float:
    """Step-wise average precision (not trapezoidal area)."""
    y, s = _validate(y_true, y_score)
    _require_positives(y)
    return float(average_precision_score(y, s))


def recall_at_precision(
    y_true: ArrayLike, y_score: ArrayLike, target_precision: float
) -> RecallAtPrecision:
    """Highest recall among thresholds with precision >= target_precision.

    Tied scores share one threshold, as in scikit-learn. If no threshold meets
    the target: recall 0.0, threshold inf, precision 0.0, reachable False.
    """
    if not 0 < target_precision <= 1:
        raise ValueError("target_precision must be in (0, 1]")
    y, s = _validate(y_true, y_score)
    _require_positives(y)
    precision, recall, thresholds = precision_recall_curve(y, s)
    # The last curve point (precision 1, recall 0) has no threshold.
    precision, recall = precision[:-1], recall[:-1]
    meets = np.flatnonzero((precision >= target_precision) & (recall > 0))
    if len(meets) == 0:
        return RecallAtPrecision(0.0, float("inf"), 0.0, False)
    # Thresholds ascend, so the last of the best-recall points is the strictest.
    best = meets[recall[meets] == recall[meets].max()][-1]
    return RecallAtPrecision(
        float(recall[best]), float(thresholds[best]), float(precision[best]), True
    )


def precision_at_k(y_true: ArrayLike, y_score: ArrayLike, k: int = DEFAULT_K) -> float:
    """Precision among the k highest-scored rows.

    Ties are broken pessimistically: among equal scores, negatives rank first.
    With fewer than k rows, all rows are alerted and the denominator is that count.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    y, s = _validate(y_true, y_score)
    order = np.lexsort((y, -s))  # by score descending, then label ascending
    return float(y[order][:k].mean())


def precision_ceiling(y_true: ArrayLike, k: int = DEFAULT_K) -> float:
    """Best precision@k any model could get on these labels."""
    if k < 1:
        raise ValueError("k must be at least 1")
    y = np.asarray(y_true)
    alerts = min(k, len(y))
    return float(min(alerts, y.sum()) / alerts)
