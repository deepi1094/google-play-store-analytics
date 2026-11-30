"""Docs must match the numbers the notebooks actually produced (reports/metrics/*.json).

If a notebook is re-run and a result changes, these tests fail until the README and
reports are updated, so the written claims can never silently drift from the code.
"""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "reports" / "metrics"


def load(name):
    path = METRICS / name
    if not path.exists():
        pytest.skip(f"{name} not generated yet (run the notebooks)")
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def readme():
    return (ROOT / "README.md").read_text()


def test_cleaning_numbers_in_readme(readme):
    m = load("01_cleaning.json")
    assert f"{m['clean_rows']:,}" in readme
    assert f"{m['raw_rows']:,}" in readme
    assert f"{m['genuine_ratings']:,}" in readme


def test_model_numbers_in_readme(readme):
    m = load("02_modeling.json")
    final = m["final_model"]
    assert f"**{final} (final)**" in readme
    assert f"{m['test'][final]['ROC-AUC']:.3f}" in readme
    assert f"threshold of {m['threshold']:.2f}" in readme
    for metric in ("Accuracy", "Precision", "Recall", "F1"):
        assert f"{m['tuned'][metric]:.3f}" in readme, metric
    assert (ROOT / "models" / f"popularity_{final.lower().replace(' ', '_')}.joblib").exists()


def test_model_numbers_in_notebook_findings():
    m = load("02_modeling.json")
    nb = (ROOT / "notebooks" / "02_predictive_modeling.ipynb").read_text()
    assert f"threshold **{m['threshold']:.2f}**" in nb
    assert f"F1 **{m['tuned']['F1']:.3f}**" in nb


def test_eda_numbers_in_readme_and_report(readme):
    m = load("03_eda.json")
    report = (ROOT / "reports" / "03_eda_report.md").read_text()
    for text in (readme, report):
        assert f"Gini {m['gini']:.2f}" in text or f"Gini = {m['gini']:.2f}" in text
        assert f"{m['top1_share']:.1%}" in text
    assert f"{m['genuine_ratings']:,}" in report
    for hypothesis, effect in m["effects"].items():
        assert f"{effect:+.3f}" in report, hypothesis
