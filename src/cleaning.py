"""Reusable cleaning pipeline for the Google Play Store apps dataset.

The notebook `notebooks/01_data_cleaning_and_visualization.ipynb` explains every
step; this module runs the same steps in one call so later stages (modeling,
EDA, domain analysis) start from identical clean data.

Usage
-----
    python -m src.cleaning                     # writes data/processed/googleplaystore_cleaned.csv

    from src.cleaning import load_clean
    df = load_clean()                          # cleaned DataFrame
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "googleplaystore.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "googleplaystore_cleaned.csv"

COLUMN_ORDER = [
    "App", "Category", "Primary_Genre", "Genres", "Genre_Count", "Type", "Price", "Price_Outlier",
    "Rating", "Rating_Imputed", "Reviews", "Installs", "Install_Bucket", "Reviews_per_Install",
    "Size_MB", "Size_Varies", "Content_Rating", "Last_Updated", "Update_Year", "Days_Since_Update",
    "Current_Ver", "Android_Ver", "Min_Android", "Est_Revenue_USD",
]
INSTALL_BINS = [-1, 1_000, 100_000, 10_000_000, np.inf]
SCRAPE_DATE = pd.Timestamp("2018-08-08")   # latest "Last Updated" in the source: fixed reference for recency features
INSTALL_LABELS = ["≤1K", "1K–100K", "100K–10M", ">10M"]


def load_raw(path: Path | str = RAW_PATH) -> pd.DataFrame:
    """Read the raw CSV with every column as text, so nothing is silently coerced."""
    return pd.read_csv(path, dtype=str)


def _repair_shifted_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rows whose Category is numeric lost their category and are shifted one column left."""
    bad = df["Category"].str.fullmatch(r"[0-9.]+").fillna(False)
    if bad.any():
        cols = df.columns.tolist()
        idx = df.index[bad]
        df.loc[idx, cols[2:]] = df.loc[idx, cols[1:-1]].values
        df.loc[idx, "Category"] = "UNKNOWN"
        df.loc[idx, "Genres"] = "Unknown"
    return df


def _to_number(s: pd.Series) -> pd.Series:
    s = s.str.strip().str.replace(",", "", regex=False)
    mult = np.where(s.str.endswith("M"), 1e6, np.where(s.str.endswith("k"), 1e3, 1))
    return pd.to_numeric(s.str.rstrip("Mk+"), errors="coerce") * mult


def _parse_types(df: pd.DataFrame) -> pd.DataFrame:
    df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")
    df["Reviews"] = _to_number(df["Reviews"]).astype("Int64")
    df["Size_Varies"] = df["Size"].eq("Varies with device")
    size = df["Size"].where(~df["Size_Varies"])
    df["Size_MB"] = np.where(
        size.str.endswith("k"),
        pd.to_numeric(size.str.rstrip("k"), errors="coerce") / 1024,
        pd.to_numeric(size.str.rstrip("M"), errors="coerce"),
    ).round(3)
    df["Installs"] = pd.to_numeric(df["Installs"].str.replace(r"[+,]", "", regex=True), errors="coerce").astype("Int64")
    df["Price"] = pd.to_numeric(df["Price"].str.replace("$", "", regex=False), errors="coerce")
    df["Last Updated"] = pd.to_datetime(df["Last Updated"], format="%B %d, %Y", errors="coerce")
    df["Min_Android"] = pd.to_numeric(df["Android Ver"].str.extract(r"^(\d+\.\d+)")[0], errors="coerce")
    return df.drop(columns="Size")


def _standardise_labels(df: pd.DataFrame) -> pd.DataFrame:
    df["App"] = df["App"].str.strip().str.replace(r"\s+", " ", regex=True)
    df["Category"] = df["Category"].str.replace("_", " ").str.title().str.replace(" And ", " & ")
    df["Primary_Genre"] = df["Genres"].str.split(";").str[0]
    df["Genre_Count"] = df["Genres"].str.count(";") + 1
    fix = df["Type"].isna() | ~df["Type"].isin(["Free", "Paid"])
    df.loc[fix, "Type"] = np.where(df.loc[fix, "Price"] > 0, "Paid", "Free")
    return df


def _deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact copies, then keep one row per app (and its case variants).

    Preference order, fully deterministic regardless of input row order:
      1. most reviews (latest snapshot)
      2. most recent update
      3. a specific category over "Family" (the Play Store's "Designed for Families"
         overlay listing, not the app's primary category)
      4. alphabetical category as a final tie-break
    """
    df = df.drop_duplicates()
    df = (df.assign(_family=df["Category"].eq("Family"))
            .sort_values(["Reviews", "Last Updated", "_family", "Category"],
                         ascending=[False, False, True, True], kind="mergesort")
            .drop(columns="_family")
            .drop_duplicates(subset="App", keep="first"))
    # Case variants of one listing ("AppLock" / "Applock"): same name ignoring case, same category and install band
    key = [df["App"].str.lower(), df["Category"], df["Installs"]]
    return df[~df.groupby(key).cumcount().gt(0)].sort_index()


def _impute(df: pd.DataFrame) -> pd.DataFrame:
    df["Install_Bucket"] = pd.cut(df["Installs"], INSTALL_BINS, labels=INSTALL_LABELS)
    df["Rating_Imputed"] = df["Rating"].isna()
    grp = df.groupby(["Category", "Install_Bucket"], observed=True)["Rating"].transform("median")
    df["Rating"] = (df["Rating"].fillna(grp)
                    .fillna(df.groupby("Category")["Rating"].transform("median"))
                    .fillna(df["Rating"].median()).round(1))
    for c in ["Current Ver", "Android Ver"]:
        df[c] = df[c].fillna("Varies with device")
    df["Content Rating"] = df["Content Rating"].fillna(df["Content Rating"].mode()[0])
    return df


def _flag_price_outliers(df: pd.DataFrame) -> pd.DataFrame:
    paid = df.loc[df["Type"] == "Paid", "Price"]
    q1, q3 = paid.quantile([0.25, 0.75])
    df["Price_Outlier"] = df["Price"] > q3 + 1.5 * (q3 - q1)
    return df


def _engineer(df: pd.DataFrame) -> pd.DataFrame:
    df["Days_Since_Update"] = (SCRAPE_DATE - df["Last Updated"]).dt.days.clip(lower=0)
    df["Update_Year"] = df["Last Updated"].dt.year
    df["Est_Revenue_USD"] = (df["Price"] * df["Installs"].astype(float)).round(0)
    df["Reviews_per_Install"] = (df["Reviews"].astype(float)
                                 / df["Installs"].astype(float).replace(0, np.nan)).round(4)
    df = df.rename(columns={"Content Rating": "Content_Rating", "Last Updated": "Last_Updated",
                            "Current Ver": "Current_Ver", "Android Ver": "Android_Ver"})
    return df[COLUMN_ORDER].reset_index(drop=True)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Run the full pipeline on a raw (all-text) DataFrame and return the clean one."""
    df = raw.copy()
    for step in (_repair_shifted_rows, _parse_types, _standardise_labels, _deduplicate,
                 _impute, _flag_price_outliers, _engineer):
        df = step(df)
    return df


def _is_stale(path: Path) -> bool:
    """Processed file is missing, or older than the raw data or this module."""
    if not path.exists():
        return True
    sources = [RAW_PATH, Path(__file__)]
    return any(src.exists() and src.stat().st_mtime > path.stat().st_mtime for src in sources)


def load_clean(path: Path | str = CLEAN_PATH) -> pd.DataFrame:
    """Load the processed CSV with correct dtypes, rebuilding it first if it is missing or stale."""
    path = Path(path)
    if path == CLEAN_PATH and _is_stale(path):
        main()
    df = pd.read_csv(path, parse_dates=["Last_Updated"])
    df["Install_Bucket"] = pd.Categorical(df["Install_Bucket"], categories=INSTALL_LABELS, ordered=True)
    return df


def main() -> None:
    df = clean(load_raw())
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False)
    print(f"wrote {CLEAN_PATH.relative_to(ROOT)}  ({len(df):,} rows × {df.shape[1]} columns)")


if __name__ == "__main__":
    main()
