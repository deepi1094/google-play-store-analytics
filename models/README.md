# Model card: app popularity classifier

| | |
|---|---|
| **File** | `popularity_gradient_boosting.joblib` (dict: `model`, `model_name`, `threshold`, `features`, `target`, `test_metrics`) |
| **Task** | binary classification: will an app reach **≥ 1,000,000 installs**? |
| **Algorithm** | scikit-learn `HistGradientBoostingClassifier` with native categorical splits, tuned by 5-fold grid search on ROC-AUC |
| **Selection** | one-standard-error rule on cross-validation: the simplest model within 1 SE of the best (Random Forest was statistically tied) |
| **Training data** | 7,724 apps (80 % stratified split) from the cleaned 2018 Google Play Store dataset |
| **Built by** | [`notebooks/02_predictive_modeling.ipynb`](../notebooks/02_predictive_modeling.ipynb) |

## Inputs
15 listing-level features (see `src/modeling.py`): `Price`, `Size_MB`, `Min_Android`, `Days_Since_Update`, `Genre_Count`, `Version_Major`, `Name_Length`, `Size_Varies`, `Is_Paid`, `Multi_Genre`, `Version_Varies`, `Name_NonASCII`, `Category`, `Primary_Genre`, `Content_Rating`.

**Excluded on purpose (target leakage):** installs-derived columns, `Reviews` (ROC-AUC 0.987 on its own), and ratings (imputed per install band).

## Performance (held-out test set, 1,932 apps)
Exact numbers are in [`reports/metrics/02_modeling.json`](../reports/metrics/02_modeling.json) and the [README](../README.md#stage-02-predictive-modeling). In summary: ROC-AUC ≈ 0.88 with a 95 % bootstrap CI of about ±0.015, and well-calibrated probabilities.

## Usage
```python
import joblib
from src.cleaning import load_clean
from src.modeling import make_dataset

bundle = joblib.load("models/popularity_gradient_boosting.joblib")
X, _ = make_dataset(load_clean())
proba = bundle["model"].predict_proba(X)[:, 1]
likely_hit = proba >= bundle["threshold"]
```
For a new listing, build a one-row DataFrame with the cleaned columns (`App`, `Category`, `Primary_Genre`, `Genre_Count`, `Type`, `Price`, `Size_MB`, `Size_Varies`, `Content_Rating`, `Days_Since_Update`, `Current_Ver`, `Min_Android`, `Installs`) and pass it through `make_dataset`. `Installs` is only used to build the target, so any value works.

## Limitations
- Trained on a **2018 snapshot**, so market dynamics have changed since then. Treat scores as relative rankings.
- `Days_Since_Update` is measured from the scrape date (2018-08-08). For new data, measure from the scoring date.
- Associations aren't causal: "recently updated" partly reflects apps that are already successful.
- Not suitable for decisions about individual developers. It's intended for portfolio-level screening and research.
