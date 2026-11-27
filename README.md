# Task 1: Data Cleaning & Visualization (Google Play Store Apps)

Thiranex Data Science Internship, Task 1.

## Dataset
`data/googleplaystore.csv`: Google Play Store Apps (Kaggle, Lavanya Gupta, 2018 scrape). 10,841 rows × 13 columns.

## What the notebook does
| Step | Problem | Fix |
|---|---|---|
| Corrupted row | 1 row shifted one column left (Rating = 19) | shifted back, category marked UNKNOWN |
| Types | `19M`, `201k`, `10,000+`, `$4.99`, `3.0M`, text dates | parsed to MB / int / USD / datetime |
| Labels | `ART_AND_DESIGN`, multi-valued `Genres` | title case, primary genre + genre count |
| Duplicates | 483 exact + 698 repeat snapshots of the same app | dropped; kept the snapshot with the most reviews |
| Validation | reviews vs installs, rating 1–5, prices, dates | checked against install *bucket* ranges; nothing invalid left |
| Missing | 1,463 ratings (50% of apps with ≤1K installs) | median by category × install bucket, with a `Rating_Imputed` flag |
| Outliers | "I'm rich" apps at $399.99 | IQR-flagged (`Price_Outlier`), not deleted |
| Features | none | days since update, update year, install bucket, reviews per install, est. revenue |

Result: **10,841 → 9,660 clean rows, 24 typed columns, 0 unintended missing cells.**

## Files
- `Data_Cleaning_and_Visualization.ipynb`: the full notebook, executed
- `Data_Cleaning_and_Visualization.html`: the same notebook, viewable in a browser
- `outputs/googleplaystore_cleaned.csv`: the cleaned dataset
- `outputs/data_dictionary.csv`: column types and examples
- `outputs/figures/`: 13 charts, including `13_dashboard.png`
- `build_notebook.py`: regenerates the notebook

## Run it
Locally:
```bash
uv venv && uv pip install pandas numpy matplotlib seaborn jupyter
jupyter notebook Data_Cleaning_and_Visualization.ipynb
```
Or upload the notebook and `data/googleplaystore.csv` to Google Colab.

## Still to do (by Deepika)
1. Run the notebook top to bottom and read every explanation cell.
2. Fill in the two **✍️ Your turn** cells (key findings and reflections) in your own words.
3. Push the folder to a public GitHub repo.
4. Write a public LinkedIn post: what you did, 2–3 chart screenshots (the dashboard is the best one), tag **@Thiranex**, and use `#Thiranex #Internship #DataScience`.
5. On the dashboard, click Task 1 → **Submit Work** and paste the link.
