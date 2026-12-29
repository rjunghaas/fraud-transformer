"""Score a predictions CSV: python3 -m fraud.eval --preds p.csv --config c.json"""

import argparse
import json
from pathlib import Path

import pandas as pd

from fraud.eval.metrics import DEFAULT_K, precision_ceiling, recall_at_precision
from fraud.eval.scoring import score_predictions
from fraud.eval.tracking import log_to_mlflow

DEFAULTS = {"k": DEFAULT_K, "n_boot": 1000, "seed": 0}
ALLOWED = set(DEFAULTS) | {"target_precision", "run_name", "model", "dataset", "split"}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python3 -m fraud.eval", description=__doc__)
    parser.add_argument("--preds", required=True, type=Path, help="CSV: y_true, y_score[, group]")
    parser.add_argument("--config", required=True, type=Path, help="JSON run config")
    args = parser.parse_args(argv)

    config = {**DEFAULTS, **json.loads(args.config.read_text())}
    unknown = set(config) - ALLOWED
    if unknown:
        parser.error(f"unknown config keys: {sorted(unknown)}")
    if "target_precision" not in config:
        parser.error("config needs target_precision")

    preds = pd.read_csv(args.preds)
    results = score_predictions(
        preds,
        target_precision=config["target_precision"],
        k=config["k"],
        n_boot=config["n_boot"],
        seed=config["seed"],
    )
    operating = recall_at_precision(preds["y_true"], preds["y_score"], config["target_precision"])
    extras = {
        "precision_ceiling": precision_ceiling(preds["y_true"], config["k"]),
        "target_reachable": float(operating.reachable),
        "n_rows": len(preds),
        "n_positives": int(preds["y_true"].sum()),
    }
    digest = log_to_mlflow(
        {**results, **extras}, config, config.get("run_name", args.preds.stem)
    )

    print(f"rows {extras['n_rows']}  positives {extras['n_positives']}  config {digest}")
    for name, r in results.items():
        print(f"{name:22s} {r.point:.4f}  95% CI [{r.lo:.4f}, {r.hi:.4f}]"
              f"  degenerate {r.n_degenerate}/{r.n_boot}")
    print(f"precision@{config['k']} ceiling: {extras['precision_ceiling']:.4f}")
    if not operating.reachable:
        print(f"target precision {config['target_precision']} is not reachable")


if __name__ == "__main__":
    main()
