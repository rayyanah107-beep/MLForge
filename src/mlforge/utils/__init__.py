"""Shared helpers: input validation and small numerical utilities."""

from .validation import (
    NotFittedError,
    check_X,
    check_consistent_length,
    check_is_fitted,
    check_random_state,
    check_y_classification,
    check_y_regression,
)

__all__ = [
    "NotFittedError",
    "check_X",
    "check_consistent_length",
    "check_is_fitted",
    "check_random_state",
    "check_y_classification",
    "check_y_regression",
]
