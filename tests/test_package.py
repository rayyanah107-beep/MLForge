"""Smoke tests: the package installs, exposes a version and its layout is importable."""

import importlib
import re

import pytest

import mlforge

SUBPACKAGES = [
    "utils",
    "preprocessing",
    "metrics",
    "linear_model",
    "neural_network",
    "optim",
    "tree",
    "neighbors",
    "cluster",
]


def test_version_is_a_release_string():
    assert isinstance(mlforge.__version__, str)
    assert re.fullmatch(r"\d+\.\d+\.\d+", mlforge.__version__)


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_is_importable(name):
    module = importlib.import_module(f"mlforge.{name}")
    assert module.__doc__, f"mlforge.{name} should have a module docstring"