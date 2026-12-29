"""Percentile bootstrap confidence intervals."""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike


class BootstrapResult(NamedTuple):
    point: float
    lo: float
    hi: float
    n_boot: int  # resamples requested
    n_degenerate: int  # resamples skipped because they had no positives


def bootstrap_ci(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
    groups: ArrayLike | None = None,
) -> BootstrapResult:
    """(1 - alpha) interval for metric_fn, stratified by label.

    Without groups, rows are resampled within each label. With groups (cards),
    whole groups are resampled, stratified by whether the group has any positive.
    The class balance then varies a little between resamples.
    """
    y = np.asarray(y_true)
    s = np.asarray(y_score)
    if len(y) != len(s):
        raise ValueError("y_true and y_score must be the same length")
    point = float(metric_fn(y, s))

    if groups is None:
        strata = [np.flatnonzero(y == label) for label in (0, 1)]
    else:
        g = np.asarray(groups)
        if len(g) != len(y):
            raise ValueError("groups must be the same length as y_true")
        _, codes = np.unique(g, return_inverse=True)
        order = np.argsort(codes, kind="stable")  # rows laid out group by group
        sizes = np.bincount(codes)
        starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
        has_positive = np.bincount(codes, weights=y) > 0
        strata = [np.flatnonzero(has_positive == flag) for flag in (False, True)]

    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        drawn = np.concatenate(
            [rng.choice(stratum, size=len(stratum)) for stratum in strata if len(stratum)]
        )
        if groups is None:
            rows = drawn
        else:
            # Expand each drawn group into its row positions.
            n = sizes[drawn]
            offsets = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
            rows = order[np.repeat(starts[drawn], n) + offsets]
        if y[rows].sum() == 0:
            continue
        values.append(metric_fn(y[rows], s[rows]))

    if not values:
        raise ValueError("every bootstrap resample was degenerate")
    lo, hi = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return BootstrapResult(point, float(lo), float(hi), n_boot, n_boot - len(values))
