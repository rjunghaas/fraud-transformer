# fraud-transformer

Card fraud detection: an XGBoost baseline against a PyTorch Transformer encoder.

## Data

Datasets are not included in this repository. Download them and place them under `data/`.

| Dataset | Source | Expected path |
|---|---|---|
| Kaggle ULB Credit Card Fraud (mlg-ulb) | https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud | `data/creditcard.csv` |
| IBM TabFormer synthetic transactions | https://github.com/IBM/TabFormer | `data/credit_card/card_transaction.v1.csv` |

## Scoring predictions

```bash
python3 -m pip install -r requirements.txt
python3 -m pip install -e . --no-deps
python3 -m fraud.eval --preds preds.csv --config config.json
```

`preds.csv` has columns `y_true`, `y_score` and optionally `group` (card ID).
`config.json` needs `target_precision`; `k` (default 100), `n_boot`, `seed`,
`run_name`, `model`, `dataset` and `split` are optional.
