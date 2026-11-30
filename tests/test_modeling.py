import numpy as np
import pandas as pd
import pytest

from src.cleaning import load_clean
from src.modeling import FEATURES, make_dataset, make_gradient_boosting, make_preprocessor

LEAKY = {"Installs", "Install_Bucket", "Est_Revenue_USD", "Reviews", "Reviews_per_Install", "Rating", "Rating_Imputed"}


@pytest.fixture(scope="module")
def data():
    return make_dataset(load_clean())


def test_no_leaky_features():
    assert not LEAKY & set(FEATURES)


def test_target_is_binary_and_imbalanced(data):
    _, y = data
    assert set(y.unique()) == {0, 1}
    assert 0.30 < y.mean() < 0.40


def test_feature_matrix_columns(data):
    X, _ = data
    assert X.columns.tolist() == FEATURES


def test_version_major_parsing():
    base = load_clean().head(4).copy()
    base["Current_Ver"] = ["2.3.1", "v10.0", "2018.08.01", "Varies with device"]
    X, _ = make_dataset(base)
    assert X["Version_Major"].iloc[0] == 2
    assert X["Version_Major"].iloc[1] == 10
    assert np.isnan(X["Version_Major"].iloc[2])          # date-style version -> missing
    assert np.isnan(X["Version_Major"].iloc[3]) and X["Version_Varies"].iloc[3] == 1


def test_non_ascii_name_flag():
    base = load_clean().head(2).copy()
    base["App"] = ["Calculator", "카카오톡 KakaoTalk"]
    X, _ = make_dataset(base)
    assert X["Name_NonASCII"].tolist() == [0, 1]


@pytest.mark.parametrize("builder", [lambda: make_preprocessor(scale=True), lambda: make_preprocessor(scale=False)])
def test_preprocessor_handles_unseen_categories_and_missing(data, builder):
    X, _ = data
    prep = builder().fit(X)
    new = X.head(3).copy()
    new["Category"] = "Brand New Category"
    new["Size_MB"] = np.nan
    out = prep.transform(new)
    assert not np.isnan(out).any()


def test_gradient_boosting_trains_and_predicts(data):
    X, y = data
    sample = X.sample(1500, random_state=0)
    model = make_gradient_boosting(max_iter=50).fit(sample, y.loc[sample.index])
    proba = model.predict_proba(X.head(20))[:, 1]
    assert proba.shape == (20,) and ((proba >= 0) & (proba <= 1)).all()


def test_saved_model_loads_and_scores(data):
    import joblib
    from pathlib import Path
    path = next(Path(__file__).resolve().parents[1].joinpath("models").glob("popularity_*.joblib"))
    bundle = joblib.load(path)
    X, _ = data
    assert {"model", "threshold", "features"} <= bundle.keys()
    assert bundle["features"] == FEATURES
    assert bundle["model"].predict_proba(X.head(5)).shape == (5, 2)
