"""Run every metric with its CI on one set of predictions."""

import pandas as pd

from fraud.eval.bootstrap import BootstrapResult, bootstrap_ci
from fraud.eval.metrics import DEFAULT_K, pr_auc, precision_at_k, recall_at_precision


def score_predictions(
    preds: pd.DataFrame,
    *,
    target_precision: float,
    k: int = DEFAULT_K,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, BootstrapResult]:
    """Score a frame with columns y_true, y_score and optionally group (card ID).

    recall_at_precision picks its threshold on the rows given, so on test data
    it is not a fixed operating point.
    """
    missing = {"y_true", "y_score"} - set(preds.columns)
    if missing:
        raise ValueError(f"predictions are missing columns: {sorted(missing)}")
    groups = None
    if "group" in preds.columns:
        if preds["group"].isna().any():
            raise ValueError("group column has missing values")
        groups = preds["group"].to_numpy()

    metrics = {
        "pr_auc": pr_auc,
        "recall_at_precision": lambda y, s: recall_at_precision(y, s, target_precision).recall,
        "precision_at_k": lambda y, s: precision_at_k(y, s, k),
    }
    return {
        name: bootstrap_ci(
            fn,
            preds["y_true"].to_numpy(),
            preds["y_score"].to_numpy(),
            n_boot=n_boot,
            seed=seed,
            groups=groups,
        )
        for name, fn in metrics.items()
    }
