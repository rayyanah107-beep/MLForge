"""Tests for mlforge.utils.validation (Delivery 1 of milestone M1).

The suite runs with warnings treated as errors (see pyproject.toml), so any stray
NumPy/pandas warning raised by a validator fails the test that triggered it.
"""

import copy
import decimal
import inspect

import numpy as np
import pandas as pd
import pytest

import mlforge.utils as utils
from mlforge.utils import (
    NotFittedError,
    check_consistent_length,
    check_is_fitted,
    check_random_state,
    check_X,
    check_y_classification,
    check_y_regression,
)

PUBLIC_FUNCTIONS = [
    check_X,
    check_y_regression,
    check_y_classification,
    check_consistent_length,
    check_is_fitted,
    check_random_state,
]


# =========================================================================== #
# Public surface
# =========================================================================== #
def test_public_names_are_exported():
    expected = {
        "NotFittedError",
        "check_X",
        "check_y_regression",
        "check_y_classification",
        "check_consistent_length",
        "check_is_fitted",
        "check_random_state",
    }
    assert set(utils.__all__) == expected
    assert all(hasattr(utils, name) for name in expected)


def test_check_X_signature_matches_approved_api():
    params = inspect.signature(check_X).parameters
    assert list(params) == ["X", "n_features"]
    assert params["n_features"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["n_features"].default is None


@pytest.mark.parametrize("func", PUBLIC_FUNCTIONS, ids=lambda f: f.__name__)
def test_public_functions_document_their_exceptions(func):
    assert func.__doc__ and "Raises" in func.__doc__


def test_not_fitted_error_is_a_value_error():
    assert issubclass(NotFittedError, ValueError)


# =========================================================================== #
# check_X: accepted inputs
# =========================================================================== #
BASE = np.array([[1.0, 2.0], [3.0, 4.5], [-5.0, 0.0]])

CONTAINERS = {
    "ndarray": lambda a: a.copy(),
    "list": lambda a: a.tolist(),
    "tuple_of_tuples": lambda a: tuple(tuple(row) for row in a.tolist()),
    "dataframe": lambda a: pd.DataFrame(a, columns=["a", "b"], index=[10, 20, 30]),
    "object_array": lambda a: a.astype(object),
    "float32": lambda a: a.astype(np.float32),
}


@pytest.mark.parametrize("make", CONTAINERS.values(), ids=CONTAINERS.keys())
def test_check_X_gives_the_same_result_for_every_container(make):
    out = check_X(make(BASE))
    assert out.dtype == np.float64
    assert out.shape == BASE.shape
    np.testing.assert_array_equal(out, BASE)


@pytest.mark.parametrize(
    "dtype", [np.int8, np.int32, np.int64, np.uint8, np.uint64, np.float32, np.float64, np.bool_]
)
def test_check_X_accepts_every_real_numeric_dtype(dtype):
    out = check_X(np.array([[0, 1], [1, 0]], dtype=dtype))
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out, [[0.0, 1.0], [1.0, 0.0]])


def test_check_X_booleans_become_zero_and_one():
    out = check_X([[True, False], [False, True]])
    np.testing.assert_array_equal(out, [[1.0, 0.0], [0.0, 1.0]])


def test_check_X_returns_c_contiguous_copy_that_shares_no_memory():
    original = np.asfortranarray(np.arange(6, dtype=np.float64).reshape(3, 2))
    out = check_X(original)
    assert out.flags["C_CONTIGUOUS"]
    assert not np.shares_memory(out, original)
    out[0, 0] = 999.0
    assert original[0, 0] == 0.0


@pytest.mark.parametrize("make", CONTAINERS.values(), ids=CONTAINERS.keys())
def test_check_X_does_not_mutate_its_input(make):
    X = make(BASE)
    before = copy.deepcopy(X)
    check_X(X)
    if isinstance(X, pd.DataFrame):
        pd.testing.assert_frame_equal(X, before)
    elif isinstance(X, np.ndarray):
        np.testing.assert_array_equal(X, before)
        assert X.dtype == before.dtype
    else:
        assert X == before


def test_check_X_dataframe_with_mixed_dtypes_and_duplicate_names():
    df = pd.DataFrame(
        [[1, 1.5, True], [2, 2.5, False]],
        columns=["a", "a", "b"],
    )
    np.testing.assert_array_equal(check_X(df), [[1.0, 1.5, 1.0], [2.0, 2.5, 0.0]])


def test_check_X_accepts_nullable_pandas_dtypes_without_missing_values():
    df = pd.DataFrame(
        {
            "i": pd.array([1, 2], dtype="Int64"),
            "f": pd.array([0.5, 1.5], dtype="Float64"),
            "b": pd.array([True, False], dtype="boolean"),
        }
    )
    np.testing.assert_array_equal(check_X(df), [[1.0, 0.5, 1.0], [2.0, 1.5, 0.0]])


def test_check_X_accepts_single_row_and_single_column():
    assert check_X([[1.0, 2.0, 3.0]]).shape == (1, 3)
    assert check_X([[1.0], [2.0], [3.0]]).shape == (3, 1)


def test_check_X_keeps_large_finite_values():
    out = check_X([[1e300, -1e300], [1e-300, 0.0]])
    np.testing.assert_array_equal(out, [[1e300, -1e300], [1e-300, 0.0]])


def test_check_X_accepts_numeric_object_arrays_with_mixed_int_and_float():
    out = check_X(np.array([[1, 2.5], [3, 4]], dtype=object))
    np.testing.assert_array_equal(out, [[1.0, 2.5], [3.0, 4.0]])


# =========================================================================== #
# check_X: rejected inputs
# =========================================================================== #
@pytest.mark.parametrize(
    "bad",
    [None, "abc", b"abc", 5, 5.0, {"a": 1}, {1, 2}, np.float64(1.0), np.int64(1), range(3)],
    ids=["None", "str", "bytes", "int", "float", "dict", "set", "np_float", "np_int", "range"],
)
def test_check_X_rejects_non_array_like_objects_with_type_error(bad):
    with pytest.raises(TypeError, match="array-like"):
        check_X(bad)


def test_check_X_rejects_1d_input_and_suggests_reshape():
    for bad in ([1.0, 2.0, 3.0], np.array([1.0, 2.0]), pd.Series([1.0, 2.0])):
        with pytest.raises(ValueError, match="reshape"):
            check_X(bad)


@pytest.mark.parametrize("bad", [np.array(1.0), np.ones((2, 2, 2))], ids=["0d", "3d"])
def test_check_X_rejects_other_dimensions(bad):
    with pytest.raises(ValueError, match="2-D"):
        check_X(bad)


@pytest.mark.parametrize(
    "bad",
    [np.empty((0, 3)), np.empty((3, 0)), [[]], pd.DataFrame({"a": []}), pd.DataFrame(index=[0, 1])],
    ids=["no_rows", "no_columns", "list_with_empty_row", "df_no_rows", "df_no_columns"],
)
def test_check_X_rejects_empty_input(bad):
    with pytest.raises(ValueError, match="empty"):
        check_X(bad)


def test_check_X_rejects_ragged_rows():
    with pytest.raises(ValueError, match="ragged|inconsistent"):
        check_X([[1.0, 2.0], [3.0]])


@pytest.mark.parametrize(
    "bad",
    [
        np.array([["a", "b"], ["c", "d"]]),
        [["a", "b"], ["c", "d"]],
        [[1, "a"], [2, "b"]],
        np.array([["1", "2"]]),
        np.array([["1", "2"]], dtype=object),  # would silently parse as numbers if cast
        np.array([[b"1", b"2"]]),
        np.array([[1, "a"]], dtype=object),
        np.array([[decimal.Decimal("1.5"), decimal.Decimal("2")]], dtype=object),
    ],
    ids=["U_array", "str_list", "mixed_list", "numeric_strings", "numeric_strings_object",
         "bytes", "mixed_object", "decimal_object"],
)
def test_check_X_rejects_non_numeric_values(bad):
    with pytest.raises(ValueError, match="non-numeric|text"):
        check_X(bad)


def test_check_X_names_the_offending_dataframe_column():
    df = pd.DataFrame({"age": [1.0, 2.0], "city": ["a", "b"]})
    with pytest.raises(ValueError, match="city"):
        check_X(df)


def test_check_X_rejects_categorical_columns_with_encoding_hint():
    df = pd.DataFrame({"x": [1.0, 2.0], "colour": pd.Categorical(["red", "blue"])})
    with pytest.raises(ValueError, match="colour.*categorical.*encode"):
        check_X(df)


@pytest.mark.parametrize(
    "bad",
    [
        pd.DataFrame({"t": pd.to_datetime(["2020-01-01", "2020-01-02"])}),
        pd.DataFrame({"d": pd.to_timedelta([1, 2], unit="s")}),
        np.array([["2020-01-01"]], dtype="datetime64[D]"),
    ],
    ids=["datetime_df", "timedelta_df", "datetime_array"],
)
def test_check_X_rejects_datetimes(bad):
    # A plain float cast would silently turn these into meaningless numbers.
    with pytest.raises(ValueError, match="datetime|timedelta"):
        check_X(bad)


def test_check_X_rejects_complex_numbers():
    with pytest.raises(ValueError, match="complex"):
        check_X(np.array([[1 + 2j, 3 + 0j]]))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "-inf"])
def test_check_X_rejects_non_finite_values_and_reports_position(bad):
    X = np.array([[1.0, 2.0], [3.0, bad]])
    with pytest.raises(ValueError, match=r"NaN|infinity") as info:
        check_X(X)
    assert "row 1, column 1" in str(info.value)


@pytest.mark.parametrize(
    "bad",
    [
        pd.DataFrame({"a": [1.0, np.nan]}),
        pd.DataFrame({"a": pd.array([1, None], dtype="Int64")}),
        np.array([[1.0, None]], dtype=object),
        np.array([[1.0, pd.NA]], dtype=object),
    ],
    ids=["df_nan", "df_nullable_na", "object_none", "object_pd_na"],
)
def test_check_X_rejects_missing_values_of_every_flavour(bad):
    with pytest.raises(ValueError, match="NaN|missing"):
        check_X(bad)


def test_check_X_rejects_infinity_inside_dataframe():
    with pytest.raises(ValueError, match="infinity"):
        check_X(pd.DataFrame({"a": [1.0, np.inf]}))


def test_check_X_does_not_mutate_input_even_when_it_raises():
    X = np.array([[1.0, np.nan], [3.0, 4.0]])
    before = X.copy()
    with pytest.raises(ValueError):
        check_X(X)
    np.testing.assert_array_equal(X, before)


# --------------------------------------------------------------------------- #
# check_X: n_features
# --------------------------------------------------------------------------- #
def test_check_X_n_features_accepts_matching_count():
    assert check_X(BASE, n_features=2).shape == (3, 2)
    assert check_X(BASE, n_features=np.int64(2)).shape == (3, 2)


def test_check_X_n_features_mismatch_message():
    with pytest.raises(ValueError, match="3 features.*expects 2"):
        check_X(np.ones((4, 3)), n_features=2)


@pytest.mark.parametrize("bad", [2.0, "2", True, np.bool_(True), [2]])
def test_check_X_rejects_non_integer_n_features(bad):
    with pytest.raises(TypeError, match="n_features"):
        check_X(BASE, n_features=bad)


@pytest.mark.parametrize("bad", [0, -1])
def test_check_X_rejects_non_positive_n_features(bad):
    with pytest.raises(ValueError, match="n_features"):
        check_X(BASE, n_features=bad)


# =========================================================================== #
# check_y_regression
# =========================================================================== #
@pytest.mark.parametrize(
    "make",
    [
        lambda a: a.copy(),
        lambda a: a.tolist(),
        lambda a: tuple(a.tolist()),
        lambda a: pd.Series(a, index=[5, 6, 7, 8]),
        lambda a: a.reshape(-1, 1),
        lambda a: pd.DataFrame({"t": a}),
        lambda a: a.astype(object),
    ],
    ids=["ndarray", "list", "tuple", "series", "column_vector", "one_column_df", "object"],
)
def test_check_y_regression_gives_the_same_flat_result_for_every_container(make):
    base = np.array([1.5, -2.0, 0.0, 7.25])
    out = check_y_regression(make(base))
    assert out.dtype == np.float64 and out.ndim == 1
    np.testing.assert_array_equal(out, base)


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint8, np.float32, np.bool_])
def test_check_y_regression_converts_numeric_dtypes_to_float64(dtype):
    out = check_y_regression(np.array([0, 1, 1], dtype=dtype))
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out, [0.0, 1.0, 1.0])


def test_check_y_regression_accepts_a_single_sample():
    assert check_y_regression([3.0]).shape == (1,)
    assert check_y_regression([[3.0]]).shape == (1,)


def test_check_y_regression_returns_independent_copy():
    y = np.array([1.0, 2.0, 3.0])
    before = y.copy()
    out = check_y_regression(y)
    assert not np.shares_memory(out, y)
    out[0] = 99.0
    np.testing.assert_array_equal(y, before)


def test_check_y_regression_accepts_nullable_dtype_without_missing_values():
    out = check_y_regression(pd.Series([1, 2], dtype="Int64"))
    np.testing.assert_array_equal(out, [1.0, 2.0])


@pytest.mark.parametrize(
    "bad",
    [np.ones((1, 5)), np.ones((4, 2)), np.ones((2, 2, 1)), np.ones(()),
     pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})],
    ids=["row_vector", "two_columns", "3d", "0d", "two_column_df"],
)
def test_check_y_regression_rejects_bad_shapes(bad):
    with pytest.raises(ValueError, match="shape|column"):
        check_y_regression(bad)


@pytest.mark.parametrize("bad", [[], np.empty((0, 1)), np.array([])], ids=["list", "column", "array"])
def test_check_y_regression_rejects_empty(bad):
    with pytest.raises(ValueError, match="empty"):
        check_y_regression(bad)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_check_y_regression_rejects_non_finite(bad):
    with pytest.raises(ValueError, match="NaN|infinity"):
        check_y_regression([1.0, bad, 2.0])


@pytest.mark.parametrize(
    "bad",
    [
        ["a", "b"],
        np.array(["1", "2"]),
        np.array(["1", "2"], dtype=object),
        pd.Series(["1", "2"]),
        pd.Series(pd.Categorical([1, 2])),
        pd.Series(pd.to_datetime(["2020-01-01", "2020-01-02"])),
        np.array([1 + 1j, 2 + 0j]),
        [1, None],
    ],
    ids=["str_list", "U_array", "numeric_strings_object", "str_series", "categorical",
         "datetime", "complex", "None_in_list"],
)
def test_check_y_regression_rejects_non_numeric_targets(bad):
    with pytest.raises(ValueError):
        check_y_regression(bad)


@pytest.mark.parametrize("bad", [None, "abc", 5, {"a": 1}])
def test_check_y_regression_rejects_non_array_like_with_type_error(bad):
    with pytest.raises(TypeError):
        check_y_regression(bad)


# =========================================================================== #
# check_y_classification: label types are preserved
# =========================================================================== #
@pytest.mark.parametrize(
    ("y", "kind", "expected"),
    [
        ([1, 0, 1], "i", [1, 0, 1]),
        (np.array([1, 0, 1], dtype=np.int32), "i", [1, 0, 1]),
        (np.array([1, 0, 1], dtype=np.uint8), "u", [1, 0, 1]),
        ([0.0, 1.0, 1.0], "f", [0.0, 1.0, 1.0]),
        (np.array([0.0, 1.0], dtype=np.float32), "f", [0.0, 1.0]),
        ([True, False], "b", [True, False]),
        (np.array([True, False]), "b", [True, False]),
        (["cat", "dog", "cat"], "U", ["cat", "dog", "cat"]),
        (np.array(["cat", "dog"]), "U", ["cat", "dog"]),
        (np.array(["cat", "dog"], dtype=object), "U", ["cat", "dog"]),
        (np.array([1, 2], dtype=object), "i", [1, 2]),
        (np.array([True, False], dtype=object), "b", [True, False]),
        (np.array([1, 2.5], dtype=object), "f", [1.0, 2.5]),
        ([1, 2.5], "f", [1.0, 2.5]),
        (pd.Series(["a", "b"]), "U", ["a", "b"]),
        (pd.Series(["a", "b"], dtype="category"), "U", ["a", "b"]),
        (pd.Series([3, 4], dtype="Int64"), "i", [3, 4]),
    ],
    ids=["int_list", "int32", "uint8", "float_list", "float32", "bool_list", "bool_array",
         "str_list", "U_array", "str_object", "int_object", "bool_object", "mixed_num_object",
         "int_float_list", "str_series", "categorical_series", "nullable_int_series"],
)
def test_check_y_classification_preserves_label_types(y, kind, expected):
    out = check_y_classification(y)
    assert out.dtype.kind == kind
    assert out.ndim == 1
    assert out.tolist() == expected


def test_check_y_classification_keeps_exact_integer_and_float_dtypes():
    assert check_y_classification(np.array([1, 2], dtype=np.int32)).dtype == np.int32
    assert check_y_classification(np.array([1.0, 2.0], dtype=np.float32)).dtype == np.float32


def test_check_y_classification_string_labels_compare_equal_to_python_strings():
    out = check_y_classification(["spam", "ham"])
    assert out[0] == "spam" and out[1] == "ham"
    assert sorted(np.unique(out)) == ["ham", "spam"]


def test_check_y_classification_accepts_single_class_and_single_sample():
    assert check_y_classification([1, 1, 1]).tolist() == [1, 1, 1]
    assert check_y_classification(["a"]).tolist() == ["a"]


def test_check_y_classification_returns_independent_copy():
    for y in (np.array([1, 0, 1]), np.array(["a", "b"]), np.array([0.5, 1.5])):
        before = y.copy()
        out = check_y_classification(y)
        assert not np.shares_memory(out, y)
        out[0] = out[1]
        np.testing.assert_array_equal(y, before)


def test_check_y_classification_does_not_mutate_list_input():
    y = ["a", "b", "a"]
    before = list(y)
    check_y_classification(y)
    assert y == before


# --------------------------------------------------------------------------- #
# check_y_classification: rejected inputs
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "bad",
    [
        [1, "a"],                                   # np.asarray would silently turn 1 into "1"
        np.array([1, "a"], dtype=object),
        [True, 2],
        ["a", None],
        [None, None],
        [1.0, np.nan],
        np.array([1.0, np.nan]),
        [0, np.inf],
        [0.0, -np.inf],
        [1, pd.NA],
        pd.Series([1, None], dtype="Int64"),
        pd.Series(["a", None]),
        np.array([[1, 2], [3]], dtype=object),      # ragged -> 1-D object array of lists
    ],
    ids=["int_and_str", "int_and_str_object", "bool_and_int", "str_and_None", "all_None",
         "list_nan", "array_nan", "list_inf", "list_neg_inf", "pd_NA", "nullable_NA",
         "str_series_None", "ragged"],
)
def test_check_y_classification_rejects_invalid_labels(bad):
    with pytest.raises(ValueError):
        check_y_classification(bad)


@pytest.mark.parametrize(
    "bad",
    [
        np.array([[1], [0]]),                       # (n, 1): use ravel()
        np.array([[1, 0]]),
        [[1], [0]],
        np.ones((2, 2, 2)),
        np.array(1),
        pd.DataFrame({"y": [0, 1]}),
    ],
    ids=["column_vector", "row_vector", "nested_list", "3d", "0d", "dataframe"],
)
def test_check_y_classification_rejects_non_1d_input(bad):
    with pytest.raises(ValueError, match="1-D"):
        check_y_classification(bad)


def test_check_y_classification_dimension_error_suggests_ravel():
    with pytest.raises(ValueError, match="ravel"):
        check_y_classification(np.array([[1], [0]]))


@pytest.mark.parametrize(
    "bad", [[], np.array([]), np.array([], dtype=str), pd.Series([], dtype=object)],
    ids=["list", "float_array", "str_array", "series"],
)
def test_check_y_classification_rejects_empty(bad):
    with pytest.raises(ValueError, match="empty"):
        check_y_classification(bad)


@pytest.mark.parametrize(
    "bad",
    [
        np.array([b"a", b"b"]),
        pd.Series(pd.to_datetime(["2020-01-01", "2020-01-02"])),
        np.array([1 + 1j, 2 + 0j]),
    ],
    ids=["bytes", "datetime", "complex"],
)
def test_check_y_classification_rejects_unsupported_dtypes(bad):
    with pytest.raises(ValueError):
        check_y_classification(bad)


@pytest.mark.parametrize("bad", [None, "abc", 5, 5.0, {"a": 1}, np.int64(1)])
def test_check_y_classification_rejects_non_array_like_with_type_error(bad):
    with pytest.raises(TypeError):
        check_y_classification(bad)


# =========================================================================== #
# check_consistent_length
# =========================================================================== #
def test_check_consistent_length_returns_none_for_matching_lengths():
    assert check_consistent_length(np.ones((3, 2)), np.ones(3)) is None
    assert check_consistent_length([[1], [2]], ["a", "b"]) is None
    assert check_consistent_length(pd.DataFrame({"a": [1, 2]}), pd.Series([0, 1])) is None


def test_check_consistent_length_reports_both_counts():
    with pytest.raises(ValueError, match="X has 3 samples but y has 2"):
        check_consistent_length(np.ones((3, 2)), [0, 1])


@pytest.mark.parametrize("bad", [5, None, np.array(3.0)])
def test_check_consistent_length_rejects_objects_without_length(bad):
    with pytest.raises(TypeError, match="length"):
        check_consistent_length(bad, [1, 2])
    with pytest.raises(TypeError, match="length"):
        check_consistent_length([1, 2], bad)


# =========================================================================== #
# check_is_fitted
# =========================================================================== #
class _Toy:
    def fit(self):
        self.coef_ = 1.0
        self.n_features_in_ = 2
        return self


def test_check_is_fitted_passes_once_attributes_exist():
    est = _Toy().fit()
    assert check_is_fitted(est, "coef_") is None
    assert check_is_fitted(est, ["coef_", "n_features_in_"]) is None
    assert check_is_fitted(est, ("coef_",)) is None


def test_check_is_fitted_raises_not_fitted_error_naming_class_and_attributes():
    with pytest.raises(NotFittedError, match=r"_Toy.*not fitted.*coef_"):
        check_is_fitted(_Toy(), "coef_")


def test_check_is_fitted_lists_only_the_missing_attributes():
    est = _Toy()
    est.coef_ = 0.0
    with pytest.raises(NotFittedError, match="n_features_in_") as info:
        check_is_fitted(est, ["coef_", "n_features_in_"])
    assert "coef_," not in str(info.value).split("missing attribute(s):")[1]


def test_check_is_fitted_counts_none_valued_attributes_as_present():
    est = _Toy()
    est.coef_ = None
    assert check_is_fitted(est, "coef_") is None


def test_check_is_fitted_is_catchable_as_value_error():
    with pytest.raises(ValueError):
        check_is_fitted(_Toy(), "coef_")


@pytest.mark.parametrize("bad", [123, None, {"coef_"}, ["coef_", 1], b"coef_"])
def test_check_is_fitted_rejects_bad_attrs_type(bad):
    with pytest.raises(TypeError):
        check_is_fitted(_Toy().fit(), bad)


@pytest.mark.parametrize("bad", [[], ()])
def test_check_is_fitted_rejects_empty_attrs(bad):
    with pytest.raises(ValueError, match="at least one"):
        check_is_fitted(_Toy().fit(), bad)


# =========================================================================== #
# check_random_state
# =========================================================================== #
def test_check_random_state_none_gives_a_generator():
    assert isinstance(check_random_state(None), np.random.Generator)


def test_check_random_state_same_seed_gives_same_stream():
    a = check_random_state(42).integers(0, 10**6, size=5)
    b = check_random_state(42).integers(0, 10**6, size=5)
    c = check_random_state(43).integers(0, 10**6, size=5)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_check_random_state_accepts_numpy_integers_and_zero():
    assert isinstance(check_random_state(np.int64(7)), np.random.Generator)
    assert isinstance(check_random_state(0), np.random.Generator)


def test_check_random_state_returns_an_existing_generator_unchanged():
    rng = np.random.default_rng(1)
    assert check_random_state(rng) is rng


def test_check_random_state_rejects_negative_seed():
    with pytest.raises(ValueError, match="non-negative"):
        check_random_state(-1)


@pytest.mark.parametrize(
    "bad", [True, False, np.bool_(True), 1.0, "1", [1], np.random.RandomState(0)],
    ids=["True", "False", "np_bool", "float", "str", "list", "RandomState"],
)
def test_check_random_state_rejects_unsupported_types(bad):
    with pytest.raises(TypeError, match="random_state"):
        check_random_state(bad)


# =========================================================================== #
# NumPy masked arrays (np.ma.MaskedArray subclasses ndarray)
# =========================================================================== #
# A masked element is a missing value. The hidden values underneath (999.0, 7, "zzz")
# must never leak through, and a mask must never be silently dropped.
def _masked_X():
    return np.ma.array([[1.0, 2.0], [999.0, 4.0]], mask=[[False, False], [True, False]])


@pytest.mark.parametrize(
    ("validator", "make"),
    [
        (check_X, _masked_X),
        (check_X, lambda: np.ma.array([[1, 2], [999, 4]], mask=[[0, 0], [1, 0]])),
        (check_X, lambda: np.ma.array([[1.0, 2.0], [3.0, 4.0]], mask=True)),
        (check_y_regression, lambda: np.ma.array([1.0, 999.0, 3.0], mask=[0, 1, 0])),
        (check_y_regression, lambda: np.ma.array([1, 999, 3], mask=[0, 1, 0])),
        (check_y_regression, lambda: np.ma.array([[1.0], [999.0], [3.0]], mask=[[0], [1], [0]])),
        (check_y_classification, lambda: np.ma.array([1, 7, 1], mask=[0, 1, 0])),
        (check_y_classification, lambda: np.ma.array(["a", "zzz", "b"], mask=[0, 1, 0])),
        (check_y_classification, lambda: np.ma.array([True, False, True], mask=[0, 1, 0])),
        (check_y_classification, lambda: np.ma.array([0.0, 1.0, 0.0], mask=[0, 1, 0])),
        (check_y_classification, lambda: np.ma.masked_invalid([0.0, np.nan, 1.0])),
    ],
    ids=["X_float", "X_int", "X_fully_masked", "y_reg_float", "y_reg_int", "y_reg_column",
         "y_clf_int", "y_clf_str", "y_clf_bool", "y_clf_float", "y_clf_masked_invalid"],
)
def test_masked_values_are_rejected_not_silently_unmasked(validator, make):
    with pytest.raises(ValueError, match="masked"):
        validator(make())


def test_masked_error_identifies_the_input_and_explains_the_problem():
    with pytest.raises(ValueError) as info:
        check_X(_masked_X())
    message = str(info.value)
    assert message.startswith("X ")
    assert "1 masked value(s)" in message
    assert "not supported" in message
    assert "compressed" in message and "filled" in message

    with pytest.raises(ValueError) as info:
        check_y_regression(np.ma.array([1.0, 2.0, 3.0], mask=[1, 1, 0]))
    assert str(info.value).startswith("y ") and "2 masked value(s)" in str(info.value)


def test_masked_input_is_not_modified_when_rejected():
    X = _masked_X()
    data_before, mask_before = X.data.copy(), X.mask.copy()
    with pytest.raises(ValueError):
        check_X(X)
    np.testing.assert_array_equal(X.data, data_before)
    np.testing.assert_array_equal(X.mask, mask_before)


def test_unmasked_nan_inside_a_masked_array_is_still_rejected_as_nan():
    with pytest.raises(ValueError, match="NaN"):
        check_X(np.ma.array([[1.0, np.nan]], mask=[[False, False]]))
    with pytest.raises(ValueError, match="NaN"):
        check_y_regression(np.ma.array([1.0, np.nan], mask=False))


# --------------------------------------------------------------------------- #
# A MaskedArray with no masked elements is treated as its underlying data
# --------------------------------------------------------------------------- #
NO_MASK_VARIANTS = {
    "nomask": lambda a: np.ma.array(a),
    "all_false_scalar_mask": lambda a: np.ma.array(a, mask=False),
    "all_false_array_mask": lambda a: np.ma.array(a, mask=np.zeros(a.shape, dtype=bool)),
    "masked_invalid_on_finite": lambda a: np.ma.masked_invalid(a),
}
# ``masked_invalid`` only works on floating-point data, so label tests of other dtypes skip it.
ANY_DTYPE_NO_MASK_VARIANTS = {
    name: make for name, make in NO_MASK_VARIANTS.items() if name != "masked_invalid_on_finite"
}


@pytest.mark.parametrize("make", NO_MASK_VARIANTS.values(), ids=NO_MASK_VARIANTS.keys())
def test_check_X_accepts_masked_array_without_masked_elements(make):
    X = make(np.array([[1.0, 2.0], [3.0, 4.0]]))
    out = check_X(X)
    assert type(out) is np.ndarray and out.dtype == np.float64
    np.testing.assert_array_equal(out, [[1.0, 2.0], [3.0, 4.0]])
    assert not np.shares_memory(out, X.data)


@pytest.mark.parametrize("make", NO_MASK_VARIANTS.values(), ids=NO_MASK_VARIANTS.keys())
def test_check_y_regression_accepts_masked_array_without_masked_elements(make):
    y = make(np.array([1.5, -2.0, 3.0]))
    out = check_y_regression(y)
    assert type(out) is np.ndarray and out.dtype == np.float64
    np.testing.assert_array_equal(out, [1.5, -2.0, 3.0])
    assert not np.shares_memory(out, y.data)


@pytest.mark.parametrize(
    ("data", "kind"),
    [
        (np.array([1, 0, 1]), "i"),
        (np.array([0.0, 1.0, 1.0]), "f"),
        (np.array([True, False, True]), "b"),
        (np.array(["cat", "dog", "cat"]), "U"),
    ],
    ids=["int", "float", "bool", "str"],
)
@pytest.mark.parametrize("make", ANY_DTYPE_NO_MASK_VARIANTS.values(), ids=ANY_DTYPE_NO_MASK_VARIANTS.keys())
def test_check_y_classification_accepts_unmasked_masked_array_and_keeps_label_type(make, data, kind):
    y = make(data)
    out = check_y_classification(y)
    assert type(out) is np.ndarray and out.dtype.kind == kind
    assert out.tolist() == data.tolist()
    assert not np.shares_memory(out, y.data)
    out[0] = out[1]
    np.testing.assert_array_equal(y.data, data)


def test_check_y_classification_accepts_masked_invalid_on_finite_float_labels():
    y = np.ma.masked_invalid(np.array([0.0, 1.0, 1.0]))
    out = check_y_classification(y)
    assert type(out) is np.ndarray and out.dtype == np.float64
    assert out.tolist() == [0.0, 1.0, 1.0]


def test_unmasked_masked_array_input_is_left_unchanged():
    y = np.ma.array([1.0, 2.0, 3.0], mask=False)
    before = y.data.copy()
    check_y_regression(y)
    np.testing.assert_array_equal(y.data, before)
    assert not np.ma.is_masked(y)


# --------------------------------------------------------------------------- #
# Masked elements inside lists, and pandas objects built from masked arrays
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("validator", "bad"),
    [
        (check_X, [[1.0, np.ma.masked], [3.0, 4.0]]),
        (check_X, ([1.0, 2.0], [np.ma.masked, 4.0])),
        (check_X, [np.ma.array([1.0, 2.0], mask=[0, 1]), np.ma.array([3.0, 4.0])]),
        (check_y_regression, [1.0, np.ma.masked, 3.0]),
        (check_y_regression, (1.0, np.ma.masked)),
        (check_y_classification, [1, np.ma.masked, 1]),
        (check_y_classification, ["a", np.ma.masked]),
    ],
    ids=["X_list", "X_tuple", "X_masked_rows", "y_reg_list", "y_reg_tuple", "y_clf_int", "y_clf_str"],
)
def test_masked_elements_inside_sequences_raise_a_clear_value_error(validator, bad):
    # Without explicit handling NumPy emits a UserWarning here and turns the element into NaN.
    with pytest.raises(ValueError, match="masked"):
        validator(bad)


def test_pandas_converts_masked_arrays_to_nan_which_is_then_rejected():
    masked = np.ma.array([1.0, 999.0, 3.0], mask=[0, 1, 0])
    with pytest.raises(ValueError, match="NaN"):
        check_y_regression(pd.Series(masked))
    with pytest.raises(ValueError, match="NaN"):
        check_X(pd.DataFrame(np.ma.array([[1.0, 2.0], [999.0, 4.0]], mask=[[0, 0], [1, 0]])))