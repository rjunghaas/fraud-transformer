"""Eval harness: metrics, bootstrap CIs, scoring and MLflow logging."""

from fraud.eval.bootstrap import BootstrapResult, bootstrap_ci
from fraud.eval.metrics import (
    DEFAULT_K,
    RecallAtPrecision,
    pr_auc,
    precision_at_k,
    precision_ceiling,
    recall_at_precision,
)
from fraud.eval.scoring import score_predictions
from fraud.eval.tracking import config_hash, log_to_mlflow

__all__ = [
    "DEFAULT_K",
    "BootstrapResult",
    "RecallAtPrecision",
    "bootstrap_ci",
    "config_hash",
    "log_to_mlflow",
    "pr_auc",
    "precision_at_k",
    "precision_ceiling",
    "recall_at_precision",
    "score_predictions",
]
