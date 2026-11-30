"""Shared feature definitions and preprocessing for the modeling stage.

Target: does an app reach 1,000,000+ installs?

Columns deliberately EXCLUDED (target leakage):
  - Installs, Install_Bucket, Est_Revenue_USD   -> built from the target itself
  - Reviews, Reviews_per_Install                -> reviews track installs almost 1:1 (Spearman 0.97)
  - Rating, Rating_Imputed                      -> missing ratings were imputed per install bucket,
                                                   and "has no rating" mostly means "few installs"
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

POPULAR_THRESHOLD = 1_000_000
TARGET = "Popular"

NUMERIC = ["Price", "Size_MB", "Min_Android", "Days_Since_Update", "Genre_Count"]
BINARY = ["Size_Varies", "Is_Paid", "Multi_Genre"]
CATEGORICAL = ["Category", "Content_Rating"]
FEATURES = NUMERIC + BINARY + CATEGORICAL


def make_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return the feature matrix X and binary target y (1 = 1M+ installs)."""
    df = df.copy()
    df["Is_Paid"] = (df["Type"] == "Paid").astype(int)
    df["Multi_Genre"] = (df["Genre_Count"] > 1).astype(int)
    df["Size_Varies"] = df["Size_Varies"].astype(int)
    y = (df["Installs"] >= POPULAR_THRESHOLD).astype(int).rename(TARGET)
    return df[FEATURES], y


def make_preprocessor(scale: bool = True) -> ColumnTransformer:
    """Impute + (optionally) scale numeric columns, one-hot encode categoricals.

    Trees don't need scaling, linear models do; the same imputation is used for both
    so every model sees identical information.
    """
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(num_steps), NUMERIC),
            ("bin", "passthrough", BINARY),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False), CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )
