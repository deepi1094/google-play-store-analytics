"""Shared feature definitions and preprocessing for the modeling stage.

Target: does an app reach 1,000,000+ installs?

Columns deliberately EXCLUDED (target leakage):
  - Installs, Install_Bucket, Est_Revenue_USD   -> built from the target itself
  - Reviews, Reviews_per_Install                -> reviews track installs almost 1:1 (Spearman 0.97)
  - Rating, Rating_Imputed                      -> missing ratings were imputed per install bucket,
                                                   and "has no rating" mostly means "few installs"
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

POPULAR_THRESHOLD = 1_000_000
TARGET = "Popular"

NUMERIC = ["Price", "Size_MB", "Min_Android", "Days_Since_Update", "Genre_Count", "Version_Major", "Name_Length"]
BINARY = ["Size_Varies", "Is_Paid", "Multi_Genre", "Version_Varies", "Name_NonASCII"]
CATEGORICAL = ["Category", "Primary_Genre", "Content_Rating"]
FEATURES = NUMERIC + BINARY + CATEGORICAL


def make_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return the feature matrix X and binary target y (1 = 1M+ installs).

    Engineered listing features:
      Version_Major   leading number of Current_Ver ("2.3.1" -> 2); date-style versions
                      ("2018.08.01") and values above 100 are treated as missing
      Version_Varies  Current_Ver is "Varies with device" (typical of large, multi-build apps)
      Name_Length     characters in the app name
      Name_NonASCII   name contains non-Latin characters (local-language apps)
    """
    df = df.copy()
    df["Is_Paid"] = (df["Type"] == "Paid").astype(int)
    df["Multi_Genre"] = (df["Genre_Count"] > 1).astype(int)
    df["Size_Varies"] = df["Size_Varies"].astype(int)
    df["Version_Varies"] = (df["Current_Ver"] == "Varies with device").astype(int)
    major = pd.to_numeric(df["Current_Ver"].str.extract(r"^\s*[vV]?(\d+)")[0], errors="coerce")
    df["Version_Major"] = major.where(major <= 100)
    df["Name_Length"] = df["App"].str.len()
    df["Name_NonASCII"] = df["App"].str.contains(r"[^\x00-\x7F]", regex=True).astype(int)
    df["Primary_Genre"] = df["Primary_Genre"].fillna("Unknown")
    y = (df["Installs"] >= POPULAR_THRESHOLD).astype(int).rename(TARGET)
    return df[FEATURES], y


def make_preprocessor(scale: bool = True) -> ColumnTransformer:
    """Median-impute numeric columns (plus missing-value indicators), optionally scale, one-hot categoricals.

    Trees don't need scaling, linear models do; imputation is identical for both
    so every model sees the same information.
    """
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(num_steps), NUMERIC),
            ("bin", "passthrough", BINARY),
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=False), CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )


def make_gradient_boosting(**params) -> Pipeline:
    """HistGradientBoosting with native categorical splits and native missing-value handling."""
    prep = ColumnTransformer(
        [
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                                   encoded_missing_value=np.nan), CATEGORICAL),
            ("rest", "passthrough", NUMERIC + BINARY),
        ],
        verbose_feature_names_out=False,
    )
    prep.set_output(transform="pandas")
    model = HistGradientBoostingClassifier(categorical_features=CATEGORICAL, random_state=42, **params)
    return Pipeline([("prep", prep), ("model", model)])
