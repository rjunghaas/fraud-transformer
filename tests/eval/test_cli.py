import json

import mlflow
import pandas as pd

from fraud.eval import config_hash
from fraud.eval.__main__ import main


def test_config_hash_ignores_key_order():
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})


def test_one_command_scores_and_logs(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    preds = tmp_path / "preds.csv"
    pd.DataFrame(
        {"y_true": [1, 0, 1, 0, 0, 1], "y_score": [0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
         "group": [1, 1, 2, 2, 3, 3]}
    ).to_csv(preds, index=False)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"target_precision": 0.6, "n_boot": 50}))

    main(["--preds", str(preds), "--config", str(config)])

    assert "pr_auc" in capsys.readouterr().out
    mlflow.set_tracking_uri(uri)
    run = mlflow.search_runs(search_all_experiments=True).iloc[0]
    assert run["params.k"] == "100"
    assert run["tags.config_hash"] == config_hash(
        {"k": 100, "n_boot": 50, "seed": 0, "target_precision": 0.6}
    )
    assert run["metrics.precision_ceiling"] == 0.5
