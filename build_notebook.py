"""Builds Data_Cleaning_and_Visualization.ipynb (Google Play Store apps dataset)."""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C = []

C += [md("""# Task 1: Data Cleaning & Visualization Project
**Thiranex Data Science Internship**

## Dataset
**Google Play Store Apps** (scraped from the Play Store in 2018, published on Kaggle by Lavanya Gupta).
10,841 rows × 13 columns: one row per app, with category, rating, reviews, size, installs, price, content rating, genres, last-update date and Android version.

It's a well-known real-world cleaning dataset because it has nearly every common data-quality problem:

| Problem | Example in this data |
|---|---|
| Corrupted / shifted row | one row where every value moved one column left (Rating = 19) |
| Duplicates | 483 exact copies, plus ~700 more repeats of the same app |
| Missing values | 1,474 missing ratings; missing Type, Version, Android Ver |
| Numbers stored as text | `"19M"`, `"201k"`, `"10,000+"`, `"$4.99"`, `"3.0M"` |
| Mixed units | app size in MB **and** KB, or `"Varies with device"` |
| Dates as text | `"January 7, 2018"` |
| Inconsistent labels | `ART_AND_DESIGN` vs `Art & Design`, multi-valued `Genres` (`Art & Design;Pretend Play`) |
| Extreme values | "I'm rich" apps priced at $399.99 |

## Plan
1. Inspect → 2. Repair the corrupted row → 3. Fix data types → 4. Remove duplicates → 5. Validate values → 6. Handle missing values → 7. Detect outliers → 8. Feature engineering → 9. Before/after report → 10. Visual report and dashboard

> Read each markdown cell before running the code under it. Cells marked **✍️ Your turn** are for your own observations and conclusions."""),
code("""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from pathlib import Path

sns.set_theme(style="whitegrid", palette="deep", font_scale=1.0)
plt.rcParams.update({"figure.dpi": 110, "axes.titleweight": "bold", "axes.titlesize": 13})
FIG = Path("outputs/figures"); FIG.mkdir(parents=True, exist_ok=True)
pd.set_option("display.max_columns", 30, "display.width", 140)
def save(name): plt.tight_layout(); plt.savefig(FIG / name, bbox_inches="tight"); plt.show()"""),

md("""## 1. Load and inspect
Load **everything as text** first (`dtype=str`). If pandas guesses types, a broken row can silently turn a whole column into the wrong type. As text, we see the data exactly as it is."""),
code("""raw = pd.read_csv("data/googleplaystore.csv", dtype=str)
print("shape:", raw.shape)
raw.head()"""),
code("""raw.info()"""),
code("""profile = pd.DataFrame({
    "missing": raw.isna().sum(),
    "missing_%": (raw.isna().mean() * 100).round(2),
    "unique": raw.nunique(),
    "example": raw.iloc[0],
})
print("exact duplicate rows:", raw.duplicated().sum(), "| repeated app names:", raw["App"].duplicated().sum())
profile"""),
code("""# The 'numeric' columns are really text. Which characters do they contain?
for col in ["Rating", "Reviews", "Size", "Installs", "Price"]:
    odd = raw[col].dropna()[~raw[col].dropna().str.fullmatch(r"[0-9.]+")]
    print(f"{col:9} non-numeric values: {odd.nunique():4}  e.g. {odd.unique()[:6].tolist()}")"""),

md("""## 2. Repair the corrupted row
One app has `Category = "1.9"`, which isn't a category at all. Looking at the whole row shows that every value moved **one column to the left** (the category was missing from the source). Rather than deleting the row, shift its values back into place. The true category is unknown, so mark it `UNKNOWN`."""),
code("""bad = raw["Category"].str.fullmatch(r"[0-9.]+").fillna(False)
display(raw[bad].T)"""),
code("""df = raw.copy()
cols = df.columns.tolist()
idx = df.index[bad]
df.loc[idx, cols[2:]] = df.loc[idx, cols[1:-1]].values   # shift right by one column
df.loc[idx, "Category"] = "UNKNOWN"
df.loc[idx, "Genres"] = "Unknown"
display(df.loc[idx].T)"""),

md("""## 3. Convert text columns into proper data types
| Column | Raw | Rule | Clean |
|---|---|---|---|
| Reviews | `"3.0M"`, `"159"` | expand the `M` suffix | integer |
| Size | `"19M"`, `"201k"`, `"Varies with device"` | k ÷ 1024 → MB; "Varies" → missing, plus a flag | float (MB) |
| Installs | `"10,000+"` | remove `,` and `+` | integer (lower bound) |
| Price | `"$4.99"`, `"0"` | remove `$` | float (USD) |
| Last Updated | `"January 7, 2018"` | `format="%B %d, %Y"` | datetime |
| Android Ver | `"4.0.3 and up"` | take the major.minor number | float |"""),
code("""def to_number(s):
    s = s.str.strip().str.replace(",", "", regex=False)
    mult = np.where(s.str.endswith("M"), 1e6, np.where(s.str.endswith("k"), 1e3, 1))
    return pd.to_numeric(s.str.rstrip("Mk+"), errors="coerce") * mult

df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")
df["Reviews"] = to_number(df["Reviews"]).astype("Int64")

df["Size_Varies"] = df["Size"].eq("Varies with device")
size = df["Size"].where(~df["Size_Varies"])
df["Size_MB"] = np.where(size.str.endswith("k"), pd.to_numeric(size.str.rstrip("k"), errors="coerce") / 1024,
                         pd.to_numeric(size.str.rstrip("M"), errors="coerce")).round(3)

df["Installs"] = pd.to_numeric(df["Installs"].str.replace(r"[+,]", "", regex=True), errors="coerce").astype("Int64")
df["Price"] = pd.to_numeric(df["Price"].str.replace("$", "", regex=False), errors="coerce")
df["Last Updated"] = pd.to_datetime(df["Last Updated"], format="%B %d, %Y", errors="coerce")
df["Min_Android"] = pd.to_numeric(df["Android Ver"].str.extract(r"^(\\d+\\.\\d+)")[0], errors="coerce")
df = df.drop(columns="Size")

print("failed conversions → Reviews:", df.Reviews.isna().sum(), "| Installs:", df.Installs.isna().sum(),
      "| Price:", df.Price.isna().sum(), "| Last Updated:", df["Last Updated"].isna().sum())
df.dtypes"""),

md("""## 4. Standardise labels
- `Category`: `ART_AND_DESIGN` becomes `Art And Design`, which reads better in charts.
- `Genres` can hold several values (`Art & Design;Pretend Play`). Keep the **primary genre** and count how many genres each app lists.
- `Type` is missing for one app, but price tells us: price 0 means `Free`, otherwise `Paid`."""),
code("""df["Category"] = df["Category"].str.replace("_", " ").str.title().str.replace(" And ", " & ")
df["Primary_Genre"] = df["Genres"].str.split(";").str[0]
df["Genre_Count"] = df["Genres"].str.count(";") + 1
type_fix = df["Type"].isna() | ~df["Type"].isin(["Free", "Paid"])
df.loc[type_fix, "Type"] = np.where(df.loc[type_fix, "Price"] > 0, "Paid", "Free")
print("Type values fixed:", type_fix.sum())
print("Type vs Price consistent:", ((df.Type == "Paid") == (df.Price > 0)).all())
df["Category"].value_counts().head(10)"""),

md("""## 5. Remove duplicates
Two levels:
1. **Exact duplicates**: identical rows. Drop them.
2. **Same app, different snapshot**: the scraper collected some apps several times, so the **review count** differs. Keep the row with the most reviews (the most recent snapshot)."""),
code("""n0 = len(df)
exact = df.duplicated().sum()
df = df.drop_duplicates()
same_app = df["App"].duplicated().sum()
display(df[df["App"] == "ROBLOX"][["App", "Category", "Rating", "Reviews", "Installs"]].head(5))
df = (df.sort_values("Reviews", ascending=False)
        .drop_duplicates(subset="App", keep="first")
        .sort_index())
print(f"exact duplicates: {exact} | extra snapshots of the same app: {same_app} | rows {n0:,} → {len(df):,}")"""),

md("""## 6. Validate values (sanity rules)
| Rule | Why |
|---|---|
| 1 ≤ Rating ≤ 5 | Play Store ratings are 1–5 stars |
| Reviews ≤ upper end of the Installs bucket | can't have more reviewers than installers. `Installs` is a **bucket** (`10,000+` = 10k–50k), so compare against the bucket's upper end, not its label |
| Price ≥ 0, Size > 0 | negative values are impossible |
| Last Updated ≤ scrape date | no future dates |"""),
code("""# Play Store buckets go 1+, 5+, 10+, 50+, 100+ ... so the upper end is ×5 after a "1", ×2 after a "5"
inst = df["Installs"].astype(float)
install_upper = np.where(inst == 0, 1, np.where(inst.astype(int).astype(str).str[0] == "1", inst * 5, inst * 2))
checks = {
    "rating out of 1-5": (~df["Rating"].between(1, 5) & df["Rating"].notna()).sum(),
    "reviews > installs (label)": (df["Reviews"] > df["Installs"]).sum(),
    "reviews > installs bucket upper end": (df["Reviews"] > install_upper).sum(),
    "negative price": (df["Price"] < 0).sum(),
    "size <= 0": (df["Size_MB"] <= 0).sum(),
    "future update date": (df["Last Updated"] > pd.Timestamp("2018-08-31")).sum(),
}
display(pd.Series(checks, name="violations").to_frame())
display(df[df["Reviews"] > df["Installs"]][["App", "Reviews", "Installs", "Rating"]])"""),
md("""**Result:** 11 apps have more reviews than their install *label*, but **none** go past the bucket's upper end. For example, *Alarmy* has 10,249 reviews with `10,000+` installs, which is fine if it has, say, 30,000 installs. So these rows are **valid**: keep them. Checking the rule against the data's real meaning stops us deleting good rows."""),

md("""## 7. Missing values: understand first, then decide
Don't just fill blindly. First ask **why** a value is missing. If ratings are missing mostly for apps with very few installs, then "missing" carries information (nobody rated the app yet). That makes it *Missing Not At Random*."""),
code("""miss = df.isna().sum().loc[lambda s: s > 0].sort_values(ascending=False)
display(miss.to_frame("missing").assign(pct=lambda d: (d.missing / len(df) * 100).round(2)))

fig, ax = plt.subplots(figsize=(11, 3.8))
sns.heatmap(df[["Rating", "Size_MB", "Min_Android", "Current Ver", "Android Ver", "Content Rating"]].isna().T,
            cbar=False, xticklabels=False, cmap="rocket_r", ax=ax)
ax.set_title("Missing values BEFORE imputation (light = missing)")
save("01_missing_before.png")"""),
code("""inst_bucket = pd.cut(df["Installs"], [-1, 1_000, 100_000, 10_000_000, np.inf],
                     labels=["≤1K", "1K–100K", "100K–10M", ">10M"])
miss_by_inst = df["Rating"].isna().groupby(inst_bucket, observed=True).mean() * 100
ax = miss_by_inst.plot(kind="bar", figsize=(7, 3.8), color=sns.color_palette("deep")[3], rot=0)
ax.yaxis.set_major_formatter(mtick.PercentFormatter()); ax.set_xlabel("Installs")
ax.set_title("% of apps with NO rating, by install count")
save("02_missing_rating_vs_installs.png")
miss_by_inst.round(1)"""),
md("""**Decision per column:**
- **Rating**: missing ratings cluster in low-install apps. Filling them with the overall mean (≈4.2) would make unpopular apps look well-rated. Instead, fill with the **median of the same category _and_ install bucket**, and keep a `Rating_Imputed` flag so the analysis can exclude these rows when needed.
- **Size_MB**: only missing where the size "Varies with device". That's a property of the app, not an error. Leave it missing and keep the `Size_Varies` flag.
- **Min_Android / Current Ver / Android Ver**: missing or "Varies with device". Fill the text with `"Varies with device"`. Leave `Min_Android` missing.
- **Content Rating**: fill with the mode (`Everyone`)."""),
code("""df["Install_Bucket"] = inst_bucket
df["Rating_Imputed"] = df["Rating"].isna()
grp_median = df.groupby(["Category", "Install_Bucket"], observed=True)["Rating"].transform("median")
df["Rating"] = df["Rating"].fillna(grp_median).fillna(df.groupby("Category")["Rating"].transform("median")) \\
                           .fillna(df["Rating"].median()).round(1)
for c in ["Current Ver", "Android Ver"]:
    df[c] = df[c].fillna("Varies with device")
df["Content Rating"] = df["Content Rating"].fillna(df["Content Rating"].mode()[0])
print("imputed ratings:", df.Rating_Imputed.sum())
df[["Rating", "Content Rating", "Current Ver", "Android Ver"]].isna().sum()"""),

md("""## 8. Outliers
**Price.** Most paid apps cost $0.99–$4.99, but a group of near-identical "I'm rich" apps cost ~$400 and do nothing. They're genuine rows, but they distort averages. Use the **IQR rule** on paid apps to flag them, and keep the flag rather than deleting them.

**Installs and Reviews** are extremely skewed (from 0 to 1 billion). These aren't errors: popularity is naturally skewed. Use **log scales** instead of removing them."""),
code("""paid = df.loc[df.Type == "Paid", "Price"]
q1, q3 = paid.quantile([.25, .75]); upper = q3 + 1.5 * (q3 - q1)
df["Price_Outlier"] = df["Price"] > upper
print(f"Paid apps: Q1=${q1:.2f}, Q3=${q3:.2f}, upper fence=${upper:.2f} → {df.Price_Outlier.sum()} outliers")
display(df[df.Price >= 200][["App", "Category", "Price", "Installs", "Rating"]].sort_values("Price", ascending=False).head(10))"""),
code("""fig, axes = plt.subplots(1, 2, figsize=(13, 4))
sns.boxplot(x=paid, ax=axes[0], color=sns.color_palette("deep")[3]); axes[0].set_title("Paid app prices: all (USD)")
sns.boxplot(x=df.loc[(df.Type == "Paid") & ~df.Price_Outlier, "Price"], ax=axes[1], color=sns.color_palette("deep")[2])
axes[1].set_title("Paid app prices: outliers flagged out")
save("03_price_outliers.png")"""),
code("""fig, axes = plt.subplots(1, 2, figsize=(13, 4))
sns.histplot(df["Reviews"].astype(float), bins=60, ax=axes[0]); axes[0].set_title("Reviews: raw scale (unreadable)")
sns.histplot(np.log10(df["Reviews"].astype(float) + 1), bins=60, ax=axes[1], color=sns.color_palette("deep")[1])
axes[1].set_title("Reviews: log10 scale"); axes[1].set_xlabel("log10(Reviews + 1)")
save("04_skew_log_scale.png")"""),

md("## 9. Feature engineering\nAdd columns that make the analysis easier."),
code("""scrape_date = df["Last Updated"].max()
df["Days_Since_Update"] = (scrape_date - df["Last Updated"]).dt.days
df["Update_Year"] = df["Last Updated"].dt.year
df["Est_Revenue_USD"] = (df["Price"] * df["Installs"].astype(float)).round(0)   # rough upper bound for paid apps
df["Reviews_per_Install"] = (df["Reviews"].astype(float) / df["Installs"].astype(float).replace(0, np.nan)).round(4)

df = df.rename(columns={"Content Rating": "Content_Rating", "Last Updated": "Last_Updated",
                        "Current Ver": "Current_Ver", "Android Ver": "Android_Ver"})
order = ["App", "Category", "Primary_Genre", "Genres", "Genre_Count", "Type", "Price", "Price_Outlier",
         "Rating", "Rating_Imputed", "Reviews", "Installs", "Install_Bucket", "Reviews_per_Install",
         "Size_MB", "Size_Varies", "Content_Rating", "Last_Updated", "Update_Year", "Days_Since_Update",
         "Current_Ver", "Android_Ver", "Min_Android", "Est_Revenue_USD"]
df = df[order].reset_index(drop=True)
df.head()"""),

md("## 10. Data-quality report: before vs after"),
code("""report = pd.DataFrame({
    "Raw": [len(raw), int(raw.isna().sum().sum()), int(raw.duplicated().sum()), int(raw.App.duplicated().sum()),
            1, int((pd.to_numeric(raw.Rating, errors="coerce") > 5).sum()), "all text (object)"],
    "Clean": [len(df), int(df.drop(columns=["Size_MB", "Min_Android", "Reviews_per_Install"]).isna().sum().sum()),
              int(df.duplicated().sum()), int(df.App.duplicated().sum()), 0,
              int((df.Rating > 5).sum()), "int / float / datetime / bool"],
}, index=["Rows", "Missing cells (excl. by-design gaps)", "Exact duplicate rows", "Repeated app names",
          "Corrupted rows", "Ratings > 5", "Column types"])
report"""),
code("""Path("outputs").mkdir(exist_ok=True)
df.to_csv("outputs/googleplaystore_cleaned.csv", index=False)
dictionary = pd.DataFrame({"column": df.columns, "dtype": df.dtypes.astype(str).values,
                           "non_null": df.notna().sum().values,
                           "example": [str(v) for v in df.iloc[0].values]})
dictionary.to_csv("outputs/data_dictionary.csv", index=False)
print("saved outputs/googleplaystore_cleaned.csv", df.shape)
dictionary"""),

md("""# Part B: Visual report (from the cleaned data)
`real` = rows with **genuine** ratings only (imputed ones excluded), used for any rating analysis."""),
code("""real = df[~df.Rating_Imputed]
top_cat = df["Category"].value_counts().head(15)
ax = top_cat.sort_values().plot(kind="barh", figsize=(9, 5.5), color=sns.color_palette("deep")[0])
ax.set_title("Top 15 categories by number of apps"); ax.set_xlabel("Apps")
for i, v in enumerate(top_cat.sort_values()): ax.text(v, i, f" {v}", va="center", fontsize=9)
save("05_apps_by_category.png")"""),
code("""inst_cat = (df.groupby("Category")["Installs"].sum().astype(float) / 1e9).sort_values(ascending=False).head(12)
ax = inst_cat.sort_values().plot(kind="barh", figsize=(9, 5), color=sns.color_palette("deep")[2])
ax.set_title("Total installs by category (billions): top 12"); ax.set_xlabel("Installs (billions)")
save("06_installs_by_category.png")"""),
code("""fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
sns.histplot(real["Rating"], bins=30, kde=True, ax=axes[0])
axes[0].axvline(real.Rating.median(), ls="--", c="k"); axes[0].set_title(f"Rating distribution (median {real.Rating.median()})")
t = df["Type"].value_counts()
axes[1].pie(t, labels=[f"{k}\\n{v:,} apps" for k, v in t.items()], autopct="%1.1f%%", startangle=90,
            wedgeprops={"width": .45}, colors=sns.color_palette("deep")[:2])
axes[1].set_title("Free vs Paid apps")
save("07_rating_and_type.png")"""),
code("""cat_rating = real.groupby("Category").filter(lambda g: len(g) >= 50).groupby("Category")["Rating"].mean().sort_values()
fig, ax = plt.subplots(figsize=(10, 6.5))
colors = [sns.color_palette("deep")[3] if v < cat_rating.median() else sns.color_palette("deep")[0] for v in cat_rating]
ax.barh(cat_rating.index, cat_rating.values, color=colors); ax.set_xlim(3.8, 4.5)
ax.axvline(cat_rating.median(), c="k", ls="--", lw=1)
ax.set_title("Average rating by category (genuine ratings, categories with ≥50 apps)")
save("08_rating_by_category.png")"""),
code("""fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.scatterplot(data=real, x=np.log10(real["Reviews"].astype(float) + 1), y="Rating", hue="Type", alpha=.35, s=14, ax=axes[0])
axes[0].set_xlabel("log10(Reviews + 1)"); axes[0].set_title("More reviews → ratings converge to ~4.3")
sns.boxplot(data=real, x="Install_Bucket", y="Rating", ax=axes[1], color=sns.color_palette("deep")[4])
axes[1].set_title("Rating by install bucket"); axes[1].set_xlabel("Installs")
save("09_reviews_installs_vs_rating.png")"""),
code("""fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
sns.histplot(df.loc[(df.Type == "Paid") & ~df.Price_Outlier, "Price"], bins=30, ax=axes[0], color=sns.color_palette("deep")[1])
axes[0].set_title("Paid app price distribution (outliers removed)"); axes[0].set_xlabel("USD")
cr = df["Content_Rating"].value_counts()
sns.barplot(x=cr.values, y=cr.index, ax=axes[1], color=sns.color_palette("deep")[5])
axes[1].set_title("Apps by content rating"); axes[1].set_xscale("log"); axes[1].set_xlabel("Apps (log scale)")
save("10_price_and_content_rating.png")"""),
code("""yr = df["Update_Year"].value_counts().sort_index()
ax = yr.plot(kind="bar", figsize=(9, 3.8), color=sns.color_palette("deep")[0], rot=0)
ax.set_title("Apps by year of last update"); ax.set_ylabel("Apps")
save("11_last_update_year.png")"""),
code("""num = df[["Rating", "Reviews", "Installs", "Size_MB", "Price", "Days_Since_Update", "Min_Android"]].astype(float)
num[["Reviews", "Installs"]] = np.log10(num[["Reviews", "Installs"]] + 1)
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(num.corr(method="spearman"), annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax, square=True)
ax.set_title("Spearman correlation (Reviews & Installs log-scaled)")
save("12_correlation.png")"""),

md("## Dashboard: key views on one page"),
code("""fig = plt.figure(figsize=(18, 11))
gs = fig.add_gridspec(2, 3, hspace=.38, wspace=.32)
k = fig.add_subplot(gs[0, 0]); k.axis("off")
kpis = [("Unique apps", f"{len(df):,}"), ("Categories", f"{df.Category.nunique()}"),
        ("Free apps", f"{(df.Type=='Free').mean():.1%}"), ("Median rating", f"{real.Rating.median():.1f} ★"),
        ("Total installs", f"{df.Installs.astype(float).sum()/1e9:.1f} B")]
for i, (lab, val) in enumerate(kpis):
    k.text(.02, .93 - i * .2, lab, fontsize=12, color="grey"); k.text(.02, .82 - i * .2, val, fontsize=21, weight="bold")
a = fig.add_subplot(gs[0, 1]); top_cat.head(10).sort_values().plot(kind="barh", ax=a); a.set_title("Top 10 categories (apps)"); a.set_ylabel("")
b = fig.add_subplot(gs[0, 2]); inst_cat.head(10).sort_values().plot(kind="barh", ax=b, color=sns.color_palette("deep")[2]); b.set_title("Installs by category (B)"); b.set_ylabel("")
c = fig.add_subplot(gs[1, 0]); sns.histplot(real.Rating, bins=25, ax=c); c.set_title("Rating distribution")
d = fig.add_subplot(gs[1, 1]); sns.boxplot(data=real, x="Install_Bucket", y="Rating", ax=d, color=sns.color_palette("deep")[4]); d.set_title("Rating vs installs"); d.set_xlabel("")
e = fig.add_subplot(gs[1, 2]); yr.plot(kind="bar", ax=e, rot=0); e.set_title("Last update year")
fig.suptitle("Google Play Store Apps: Cleaned Data Dashboard", fontsize=20, weight="bold")
plt.savefig(FIG / "13_dashboard.png", bbox_inches="tight"); plt.show()"""),
code("""# Reference numbers for writing the findings
print("Most apps:", top_cat.idxmax(), top_cat.max(), "| Most installs:", inst_cat.idxmax(), f"{inst_cat.max():.1f}B")
print("Highest-rated category:", cat_rating.idxmax(), round(cat_rating.max(), 2), "| Lowest:", cat_rating.idxmin(), round(cat_rating.min(), 2))
print("Free share:", f"{(df.Type=='Free').mean():.1%}", "| Median paid price: $", df.loc[(df.Type=='Paid') & ~df.Price_Outlier, 'Price'].median())
print("Mean rating free vs paid:", real.groupby("Type").Rating.mean().round(2).to_dict())
print("Apps updated in 2018:", f"{(df.Update_Year==2018).mean():.0%}")
print("Rows removed in cleaning:", len(raw) - len(df))"""),

md("""## ✍️ Your turn: Key findings
Write 4–6 findings **in your own words**, using the charts and the numbers printed above. For each one, say what the data shows **and** what an app developer could learn from it. Some questions to guide you:
1. Which categories are crowded (many apps), and which get the most installs? Are they the same?
2. Do paid apps get better ratings than free ones? Is the difference big?
3. What happens to ratings as apps get more installs or reviews? Why might that be?
4. What does the update-year chart say about how active developers are?
5. Anything surprising in the correlation heatmap?

*(write here)*"""),
md("""## ✍️ Your turn: Cleaning reflections
Write 3–4 lines on these: Which problem was hardest to spot? Why did we *not* fill missing ratings with the overall mean? Why did we flag the $400 apps instead of deleting them?

*(write here)*"""),
]

nb = nbf.v4.new_notebook(cells=C, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).parent / "Data_Cleaning_and_Visualization.ipynb"
nbf.write(nb, out)
print("wrote", out)
