import numpy as np
import pandas as pd
import pytest

from src.cleaning import COLUMN_ORDER, _repair_shifted_rows, _to_number, clean, load_raw


@pytest.fixture(scope="module")
def raw():
    return load_raw()


@pytest.fixture(scope="module")
def df(raw):
    return clean(raw)


@pytest.mark.parametrize("text, expected", [
    ("159", 159), ("3.0M", 3_000_000), ("201k", 201_000), ("10,000+", 10_000), ("0", 0), (" 1,000+ ", 1_000),
])
def test_to_number_parses_suffixes_and_separators(text, expected):
    assert _to_number(pd.Series([text], dtype=str)).iloc[0] == expected


def test_shifted_row_is_repaired():
    cols = ["App", "Category", "Rating", "Reviews", "Size", "Installs", "Type", "Price",
            "Content Rating", "Genres", "Last Updated", "Current Ver", "Android Ver"]
    shifted = ["X", "1.9", "19", "3.0M", "1,000+", "Free", "0", "Everyone", np.nan,
               "February 11, 2018", "1.0.19", "4.0 and up", np.nan]
    fixed = _repair_shifted_rows(pd.DataFrame([shifted], columns=cols, dtype=object)).iloc[0]
    assert fixed["Category"] == "UNKNOWN"
    assert fixed["Rating"] == "1.9" and fixed["Reviews"] == "19" and fixed["Size"] == "3.0M"
    assert fixed["Installs"] == "1,000+" and fixed["Last Updated"] == "February 11, 2018"


def test_shape_and_schema(df):
    assert len(df) == 9_656
    assert df.columns.tolist() == COLUMN_ORDER


def test_no_duplicates_of_any_kind(df):
    assert not df.duplicated().any()
    assert df["App"].is_unique
    key = df.assign(app_lower=df["App"].str.lower())[["app_lower", "Category", "Installs"]]
    assert not key.duplicated().any()


def test_app_names_are_trimmed(df):
    assert (df["App"] == df["App"].str.strip()).all()
    assert not df["App"].str.contains(r"\s{2,}").any()


def test_value_ranges(df):
    assert df["Rating"].between(1, 5).all()
    assert (df["Price"] >= 0).all()
    assert (df["Size_MB"].dropna() > 0).all() and (df["Size_MB"].dropna() <= 100).all()
    assert (df["Installs"] >= 0).all()
    assert df["Last_Updated"].between("2010-01-01", "2018-08-31").all()


def test_type_matches_price(df):
    assert ((df["Type"] == "Paid") == (df["Price"] > 0)).all()


def test_reviews_within_install_band(df):
    inst = df["Installs"].astype(float)
    upper = np.where(inst == 0, 1, np.where(inst.astype(int).astype(str).str[0] == "1", inst * 5, inst * 2))
    assert (df["Reviews"].astype(float) <= upper).all()


def test_no_unexpected_missing(df):
    allowed = {"Size_MB", "Min_Android", "Reviews_per_Install"}   # missing by design ("Varies with device", 0 installs)
    assert df.drop(columns=list(allowed)).isna().sum().sum() == 0


def test_size_missing_only_when_varies(df):
    assert df.loc[df["Size_MB"].isna(), "Size_Varies"].all()


def test_imputed_flag_marks_every_filled_rating(raw, df):
    assert df["Rating_Imputed"].sum() > 1_000
    assert df.loc[df["Rating_Imputed"], "Rating"].notna().all()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_result_independent_of_input_row_order(raw, df, seed):
    shuffled = clean(raw.sample(frac=1, random_state=seed).reset_index(drop=True))
    a = df.set_index("App").sort_index()
    b = shuffled.set_index("App").sort_index()
    assert a.index.equals(b.index)
    assert a["Category"].equals(b["Category"])
    assert a["Reviews"].equals(b["Reviews"])


def test_family_overlay_never_wins_a_tie(df):
    """Apps tied across a real category and 'Family' keep the real category."""
    chosen = df.set_index("App")["Category"]
    for app, expected in {"Candy Bomb": "Game", "Learn C++": "Education", "YouTube Gaming": "Entertainment"}.items():
        assert chosen[app] == expected


def test_recency_uses_fixed_reference_date(raw, df):
    subset = clean(raw.head(2_000))
    # compare the same snapshot of each app (a subset can hold an older snapshot than the full data)
    merged = subset.merge(df, on=["App", "Reviews", "Last_Updated"], suffixes=("_sub", "_full"))
    assert len(merged) > 1_000
    assert (merged["Days_Since_Update_sub"] == merged["Days_Since_Update_full"]).all()
    assert df["Days_Since_Update"].min() == 0
