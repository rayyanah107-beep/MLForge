"""Guard the project rule that algorithms are built from scratch on NumPy and Pandas.

The library source must not import pre-built machine learning frameworks.
This is a static check: it parses every module under src/mlforge and never imports it.
"""

import ast
from pathlib import Path

import pytest

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "mlforge"

FORBIDDEN_TOP_LEVEL = frozenset(
    {
        "sklearn",
        "scipy",
        "torch",
        "tensorflow",
        "keras",
        "jax",
        "xgboost",
        "lightgbm",
        "catboost",
        "statsmodels",
    }
)


def find_forbidden_imports(source):
    """Return the sorted forbidden top-level module names imported by `source`."""
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module]
        else:
            continue
        for name in names:
            top_level = name.split(".")[0]
            if top_level in FORBIDDEN_TOP_LEVEL:
                found.add(top_level)
    return sorted(found)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("import numpy as np", []),
        ("from . import sibling", []),
        ("import sklearn", ["sklearn"]),
        ("import sklearn.linear_model as lm", ["sklearn"]),
        ("from sklearn.tree import DecisionTreeClassifier", ["sklearn"]),
        ("import numpy\nfrom scipy import linalg", ["scipy"]),
        ("def f():\n    import torch", ["torch"]),
    ],
)
def test_detector_flags_forbidden_imports(source, expected):
    assert find_forbidden_imports(source) == expected


def test_library_source_is_scanned():
    # Guards against the scan below passing vacuously on an empty glob.
    assert SRC_ROOT.is_dir()
    assert len(list(SRC_ROOT.rglob("*.py"))) >= 10


def test_library_does_not_import_prebuilt_ml_frameworks():
    violations = {}
    for path in sorted(SRC_ROOT.rglob("*.py")):
        found = find_forbidden_imports(path.read_text(encoding="utf-8"))
        if found:
            violations[str(path.relative_to(SRC_ROOT))] = found
    assert not violations, f"Forbidden imports found: {violations}"