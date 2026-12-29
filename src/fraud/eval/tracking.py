"""MLflow logging keyed by a hash of the run config."""

import hashlib
import json

import mlflow


def config_hash(config: dict) -> str:
    """Short, key-order-independent hash of a JSON-serializable config."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def log_to_mlflow(results: dict, config: dict, run_name: str) -> str:
    """Log one run and return its config hash.

    Values in results may be BootstrapResult (logged as point, lo, hi,
    n_degenerate) or plain numbers.
    """
    digest = config_hash(config)
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tag("config_hash", digest)
        mlflow.log_params(config)
        mlflow.log_dict(config, "config.json")
        for name, value in results.items():
            if hasattr(value, "point"):
                mlflow.log_metrics(
                    {
                        name: value.point,
                        f"{name}_lo": value.lo,
                        f"{name}_hi": value.hi,
                        f"{name}_n_degenerate": value.n_degenerate,
                    }
                )
            else:
                mlflow.log_metric(name, float(value))
    return digest
