# Google Play Store Analytics

An end-to-end data science project on **9,660 Android apps** from the Google Play Store. It takes a raw, messy scrape and builds a clean, analysis-ready dataset; later stages use it for predictive modeling, exploratory analysis and a domain case study.

![Dashboard](reports/figures/01_cleaning/13_dashboard.png)

---

## Project roadmap

| Stage | Focus | Status | Deliverable |
|---|---|---|---|
| **01 · Data Cleaning & Visualization** | repair, type, de-duplicate, validate and impute the raw data; first visual report | ✅ Complete | [`notebooks/01_data_cleaning_and_visualization.ipynb`](notebooks/01_data_cleaning_and_visualization.ipynb) |
| **02 · Predictive Modeling** | predict which apps reach 1M+ installs: Logistic Regression, Decision Tree, Random Forest, plus Linear Regression on log-installs | ✅ Complete | [`notebooks/02_predictive_modeling.ipynb`](notebooks/02_predictive_modeling.ipynb) |
| 03 · Exploratory Data Analysis | statistical summaries, correlations and drivers of ratings and installs | 🔜 Planned | `notebooks/03_*` |
| 04 · Domain Case Study | end-to-end analysis of one market segment, with conclusions | 🔜 Planned | `notebooks/04_*` |

Every stage starts from the same clean data via `src.cleaning.load_clean()`, so results stay reproducible and consistent.

---

## Dataset

| | |
|---|---|
| **Source** | [Google Play Store Apps](https://www.kaggle.com/datasets/lava18/google-play-store-apps), Kaggle (Lavanya Gupta) |
| **Collected** | web scrape of the Play Store, last app update in the data: August 2018 |
| **Raw size** | 10,841 rows × 13 columns (`data/raw/googleplaystore.csv`) |
| **Clean size** | 9,660 unique apps × 24 columns (`data/processed/googleplaystore_cleaned.csv`) |

Raw columns: `App, Category, Rating, Reviews, Size, Installs, Type, Price, Content Rating, Genres, Last Updated, Current Ver, Android Ver`.

---

## Stage 01: Data cleaning

### Data-quality problems found

| Problem | Evidence in the raw data |
|---|---|
| Corrupted row | one record shifted one column left (`Category = "1.9"`, `Rating = 19`) |
| Duplicates | 483 exact duplicate rows; 1,181 repeated app names in total |
| Numbers stored as text | `"19M"`, `"201k"`, `"10,000+"`, `"$4.99"`, `"3.0M"` |
| Mixed units | app size in MB and KB, or `"Varies with device"` |
| Missing values | 1,474 ratings (13.6 %), plus `Type`, `Content Rating`, version fields |
| Text dates | `"January 7, 2018"` |
| Inconsistent labels | `ART_AND_DESIGN`; multi-valued genres such as `Art & Design;Pretend Play` |
| Extreme values | "I'm rich" novelty apps priced at $399.99 |

### Cleaning pipeline

1. **Load as text.** Every column is read as a string, so pandas can't silently coerce types around a broken row.
2. **Repair the corrupted row.** Its values are shifted back into the right columns instead of deleting the row.
3. **Parse types.** Sizes become `Size_MB` (KB ÷ 1024), install bands and reviews become integers, prices become float USD, and dates become `datetime`. `Min_Android` is extracted from `"4.0.3 and up"`.
4. **Standardise labels.** Categories are converted to title case, a primary genre and genre count are derived, and the one missing `Type` is inferred from `Price`.
5. **De-duplicate.** Exact copies are dropped first. Then, for apps captured several times, the snapshot with the most reviews (the latest) is kept.
6. **Validate.** Ratings stay in 1–5; prices, sizes and dates are checked. Reviews are compared against the *upper end* of each install band (`10,000+` means 10k–50k), so no valid rows are lost.
7. **Impute with evidence.** Missing ratings are concentrated in low-install apps (50 % of apps with ≤1K installs have no rating). They're filled with the median for the same **category × install band**, and a `Rating_Imputed` flag is kept. Values that are absent by design (`"Varies with device"`) stay missing, with a flag.
8. **Handle outliers.** Paid-app prices above the IQR fence ($10.24) are flagged in `Price_Outlier` rather than deleted. Installs and reviews are heavy-tailed by nature, so they're analysed on a log scale instead of being trimmed.
9. **Engineer features.** Adds `Install_Bucket`, `Days_Since_Update`, `Update_Year`, `Reviews_per_Install` and `Est_Revenue_USD`.

### Before and after

| Metric | Raw | Clean |
|---|---|---|
| Rows | 10,841 | 9,660 |
| Exact duplicate rows | 483 | 0 |
| Repeated app names | 1,181 | 0 |
| Corrupted rows | 1 | 0 |
| Unintended missing cells | 1,487 | 0 |
| Out-of-range ratings | 1 | 0 |
| Column types | all text | int · float · datetime · bool · category |

### Key findings

| # | Finding | Evidence |
|---|---|---|
| 1 | Crowded categories aren't the most installed | Family has 19% of apps; Game has 18% of installs; Communication averages ~35M installs per app |
| 2 | Free apps reach 100× more users | median installs 100K (free) vs 1K (paid); paid apps rate only slightly higher (4.26★ vs 4.17★) |
| 3 | Ratings become more reliable as apps grow | rating std 0.84 for ≤1K installs vs 0.21 for >10M |
| 4 | Recently updated apps rate better | 4.23★ (updated within 6 months) vs 4.05★ (2+ years) |
| 5 | Category shifts ratings moderately | Art & Design 4.36★ (best) vs Dating 3.98★ (worst) |
| 6 | Popularity doesn't predict rating | installs–reviews ρ = 0.97, but rating–installs ρ ≈ −0.10 |

The full discussion, with recommendations for developers, is at the end of the notebook.

### Visual report

| | |
|---|---|
| ![Missing ratings vs installs](reports/figures/01_cleaning/02_missing_rating_vs_installs.png) | ![Price outliers](reports/figures/01_cleaning/03_price_outliers.png) |
| ![Installs by category](reports/figures/01_cleaning/06_installs_by_category.png) | ![Rating by category](reports/figures/01_cleaning/08_rating_by_category.png) |
| ![Reviews and installs vs rating](reports/figures/01_cleaning/09_reviews_installs_vs_rating.png) | ![Correlation](reports/figures/01_cleaning/12_correlation.png) |

All 13 figures are in [`reports/figures/01_cleaning/`](reports/figures/01_cleaning/). A full rendered copy of the notebook is in [`reports/01_data_cleaning_report.html`](reports/01_data_cleaning_report.html).

---

## Stage 02: Predictive modeling

**Question:** can an app's store listing alone (category, price, size, audience, update recency) predict whether it reaches **1,000,000+ installs**? 35.2 % of apps do.

### Method
- **Leakage removed.** `Reviews` alone scores ROC-AUC 0.987 because reviews are a *result* of installs, so it's excluded, along with the install-derived columns and the imputed ratings. Only 10 honest listing-level features remain ([`src/modeling.py`](src/modeling.py)).
- **Split.** Stratified 80/20 train/test split. The test set is used once, at the end.
- **Models.** A majority-class baseline, Logistic Regression (scaled, class-balanced), and a Decision Tree and Random Forest each tuned with 5-fold grid search on ROC-AUC.
- **Evaluation.** Accuracy, precision, recall, F1 and ROC-AUC; confusion matrices; ROC and precision-recall curves; permutation importance; a decision threshold tuned on out-of-fold predictions; a train-vs-test over-fitting check.

### Results (held-out test set, 1,932 apps)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Baseline (always "<1M") | 0.648 | – | 0.000 | – | 0.500 |
| Logistic Regression | 0.738 | 0.612 | 0.699 | 0.652 | 0.806 |
| Decision Tree | 0.721 | 0.579 | 0.762 | 0.658 | 0.809 |
| **Random Forest** | **0.779** | **0.674** | **0.721** | **0.697** | **0.847** |

At the tuned threshold of 0.40, the Random Forest finds **78 % of future hits** (recall 0.778, precision 0.637). Cross-validated AUC is 0.847 ± 0.006.

| | |
|---|---|
| ![ROC and PR curves](reports/figures/02_modeling/05_roc_pr_curves.png) | ![Confusion matrices](reports/figures/02_modeling/04_confusion_matrices.png) |
| ![Permutation importance](reports/figures/02_modeling/06_permutation_importance.png) | ![Popular share by category](reports/figures/02_modeling/08_popular_rate_by_category.png) |

### Key findings
1. **Update recency is the top driver.** Shuffling `Days_Since_Update` costs 0.085 AUC.
2. **Category comes next.** The share of 1M+ apps ranges from 84 % (Entertainment) to 5 % (Medical).
3. **Paid apps rarely scale.** 2.9 % of paid apps reach 1M+ installs, against 37.9 % of free apps.
4. **Genre tags and content rating barely matter.** Each costs less than 0.01 AUC when shuffled.
5. **Exact install counts are much harder to predict.** On log-installs, Linear Regression scores R² 0.28 and Random Forest 0.40.

The trained model is saved as [`models/popularity_random_forest.joblib`](models/) (pipeline + threshold). The full analysis is in [`reports/02_predictive_modeling_report.html`](reports/02_predictive_modeling_report.html).

---

## Clean dataset schema

| Column | Type | Description |
|---|---|---|
| `App` | text | app name (unique) |
| `Category` / `Primary_Genre` / `Genres` | text | store category, first listed genre, all genres |
| `Genre_Count` | int | number of genres listed |
| `Type` / `Price` | text / float | Free or Paid; price in USD |
| `Price_Outlier` | bool | price above the IQR fence for paid apps |
| `Rating` / `Rating_Imputed` | float / bool | 1–5 star rating; `True` if the rating was imputed |
| `Reviews` / `Installs` | int | review count; lower bound of the install band |
| `Install_Bucket` | category | ≤1K · 1K–100K · 100K–10M · >10M |
| `Reviews_per_Install` | float | engagement ratio |
| `Size_MB` / `Size_Varies` | float / bool | app size; `True` if the size varies with device |
| `Content_Rating` | text | Everyone, Teen, Mature 17+, … |
| `Last_Updated` / `Update_Year` / `Days_Since_Update` | date / int / int | update recency |
| `Current_Ver` / `Android_Ver` / `Min_Android` | text / text / float | version info; minimum Android as a number |
| `Est_Revenue_USD` | float | `Price × Installs`, a rough upper bound for paid apps |

The full dictionary, with dtypes and examples, is in `data/processed/data_dictionary.csv`.

---

## Repository structure

```
google-play-store-analytics/
├── data/
│   ├── raw/                  # original Kaggle CSV (never modified)
│   └── processed/            # cleaned dataset + data dictionary
├── notebooks/
│   ├── 01_data_cleaning_and_visualization.ipynb
│   └── 02_predictive_modeling.ipynb
├── models/
│   └── popularity_random_forest.joblib
├── reports/
│   ├── figures/01_cleaning/  # stage 01 charts
│   ├── figures/02_modeling/  # stage 02 charts
│   ├── 01_data_cleaning_report.html
│   └── 02_predictive_modeling_report.html
├── src/
│   ├── cleaning.py           # reusable cleaning pipeline
│   └── modeling.py           # features, target and preprocessing
├── requirements.txt
└── README.md
```

---

## Getting started

```bash
git clone https://github.com/deepi1094/google-play-store-analytics.git
cd google-play-store-analytics
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Rebuild the clean dataset from the raw CSV:

```bash
python -m src.cleaning
```

Use it in any notebook or script:

```python
from src.cleaning import load_clean
df = load_clean()
```

Or open the notebooks in `notebooks/` (in order) with Jupyter or Google Colab to walk through every step.

Load the trained popularity model:

```python
import joblib
bundle = joblib.load("models/popularity_random_forest.joblib")
proba = bundle["model"].predict_proba(X)[:, 1]          # X built with src.modeling.make_dataset
popular = proba >= bundle["threshold"]
```

---

## Tech stack
Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Jupyter

## Author
**Deepika Manikandan**, Data Science Intern at Thiranex · [GitHub @deepi1094](https://github.com/deepi1094)

## Acknowledgements
Dataset by Lavanya Gupta on Kaggle. Built as part of the Thiranex Data Science virtual internship.
