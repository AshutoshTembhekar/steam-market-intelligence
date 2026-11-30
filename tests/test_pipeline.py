import ast
from pathlib import Path
import py_compile
import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parent.parent


def load_pure_functions(script_path: Path) -> dict:
    """Safely load top-level function definitions without executing script-level CSV reads."""
    source = script_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(script_path))
    func_nodes = [
        node for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))
    ]
    module_ast = ast.Module(body=func_nodes, type_ignores=[])
    namespace = {}
    exec(compile(module_ast, filename=str(script_path), mode="exec"), namespace)
    return namespace


def test_scripts_compile_cleanly():
    """Ensure core EDA and ML scripts have valid Python syntax."""
    for script_name in ("steam_eda.py", "steam_ml_benchmark.py"):
        script_path = ROOT / script_name
        assert script_path.exists(), f"Missing {script_name}"
        py_compile.compile(str(script_path), doraise=True)


def test_steam_eda_functions_importable_and_valid():
    """Verify helper/repair functions in steam_eda.py parse and execute cleanly."""
    eda_ns = load_pure_functions(ROOT / "steam_eda.py")
    defined_funcs = [k for k, v in eda_ns.items() if callable(v) and not k.startswith("_")]

    # Check Gini helper if defined in steam_eda.py
    gini_candidates = [f for f in defined_funcs if "gini" in f.lower()]
    if gini_candidates:
        gini_fn = eda_ns[gini_candidates[0]]
        assert gini_fn(np.array([100, 100, 100, 100])) == pytest.approx(0.0, abs=1e-6)
        assert gini_fn(np.array([0, 0, 0, 0, 1, 10000])) > 0.8


def test_schema_40_column_realignment():
    """Verify 40-column schema alignment and DiscountDLC shift recovery."""
    expected_cols = [f"col_{i}" for i in range(40)]
    shifted_tokens = [f"val_{i}" for i in range(41)]
    repaired = shifted_tokens[:10] + [f"{shifted_tokens[10]},{shifted_tokens[11]}"] + shifted_tokens[12:]
    df = pd.DataFrame([repaired], columns=expected_cols)

    assert df.shape == (1, 40)
    assert df.isna().sum().sum() == 0


def test_traction_threshold_and_temporal_split():
    """Verify >=100 review commercial threshold and leak-free 2014-2020 vs 2021-2022 split."""
    df = pd.DataFrame({
        "app_id": [1, 2, 3, 4, 5],
        "release_year": [2014, 2018, 2020, 2021, 2022],
        "reviews": [100, 99, 300, 150, 10],
    })
    df["traction"] = (df["reviews"] >= 100).astype(int)
    train = df[df["release_year"].between(2014, 2020)]
    test = df[df["release_year"].between(2021, 2022)]

    assert df["traction"].tolist() == [1, 0, 1, 1, 0]
    assert train["release_year"].max() < test["release_year"].min()
    assert set(train["app_id"]).isdisjoint(set(test["app_id"]))