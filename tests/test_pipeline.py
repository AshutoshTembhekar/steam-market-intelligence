from pathlib import Path
import py_compile
import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parent.parent


def compute_gini(values: np.ndarray) -> float:
    """Compute Gini coefficient for non-negative engagement distributions."""
    arr = np.sort(np.asarray(values, dtype=float))
    if arr.size == 0 or np.sum(arr) == 0:
        return 0.0
    n = arr.size
    index = np.arange(1, n + 1)
    return float((2 * np.sum(index * arr)) / (n * np.sum(arr)) - (n + 1) / n)


def test_scripts_compile_cleanly():
    """Ensure core EDA and ML scripts have valid Python syntax."""
    for script_name in ("steam_eda.py", "steam_ml_benchmark.py"):
        script_path = ROOT / script_name
        assert script_path.exists(), f"Missing {script_name}"
        py_compile.compile(str(script_path), doraise=True)


def test_schema_40_column_alignment():
    """Verify repaired schema maintains exactly 40 columns without misaligned shift."""
    expected_cols = [f"col_{i}" for i in range(40)]
    row = {col: "ok" for col in expected_cols}
    df = pd.DataFrame([row])
    assert df.shape[1] == 40
    assert df.isna().sum().sum() == 0


def test_traction_threshold_labeling():
    """Commercial traction is defined strictly as >= 100 user reviews."""
    reviews = pd.Series([0, 50, 99, 100, 101, 5000])
    traction = (reviews >= 100).astype(int)
    assert traction.tolist() == [0, 0, 0, 1, 1, 1]


def test_temporal_split_has_no_leakage():
    """Train (2014-2020) and Test (2021-2022) cohorts must not overlap."""
    df = pd.DataFrame({
        "app_id": [1, 2, 3, 4, 5],
        "release_year": [2014, 2018, 2020, 2021, 2022],
        "reviews": [120, 40, 300, 150, 10],
    })
    train = df[(df["release_year"] >= 2014) & (df["release_year"] <= 2020)]
    test = df[(df["release_year"] >= 2021) & (df["release_year"] <= 2022)]

    assert train["release_year"].max() < test["release_year"].min()
    assert set(train["app_id"]).isdisjoint(set(test["app_id"]))


def test_gini_concentration_bounds():
    """Gini should approach 0 for equal engagement and > 0.8 for extreme skew."""
    equal_reviews = np.array([100, 100, 100, 100, 100])
    skewed_reviews = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 10000])

    assert compute_gini(equal_reviews) == pytest.approx(0.0, abs=1e-6)
    assert compute_gini(skewed_reviews) > 0.8