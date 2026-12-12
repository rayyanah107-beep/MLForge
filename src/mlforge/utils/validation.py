"""Input validation shared by every MLForge estimator, preprocessing step and metric.

Public functions
----------------
``check_X``                  feature matrices -> 2-D float64 array
``check_y_regression``       regression targets -> 1-D float64 array
``check_y_classification``   class labels -> 1-D array with the label dtype preserved
``check_consistent_length``  X and y contain the same number of samples
``check_is_fitted``          an estimator has the attributes ``fit`` should have set
``check_random_state``       seed convention -> ``numpy.random.Generator``

Conventions
-----------
* Problems with the *contents, shape or dtype* of array data raise ``ValueError``.
  ``TypeError`` is reserved for objects that are not array-like at all (``None``,
  strings, numbers, dicts, ...) and for arguments of the wrong type.
* Validators never modify their input and always return a new array that shares no
  memory with it.
* Nothing here reshapes silently, and nothing parses text into numbers.
* A ``numpy.ma.MaskedArray`` is accepted only if none of its elements is masked, and is
  then treated as its underlying data. Masked values are missing values: they raise
  ``ValueError`` and a mask is never silently dropped.

Why some checks look stricter than ``numpy.asarray(X, dtype=float)``
--------------------------------------------------------------------
A plain cast silently accepts datetimes (as meaningless floats) and numeric-looking
strings stored in ``object`` arrays, and ``numpy.asarray([1, "a"])`` silently turns the
integer into the string ``"1"``. The helpers below inspect dtypes and element types
*before* converting anything.
"""

import numpy as np
import pandas as pd

__all__ = [
    "NotFittedError",
    "check_X",
    "check_y_regression",
    "check_y_classification",
    "check_consistent_length",
    "check_is_fitted",
    "check_random_state",
]

# What ``pandas.api.types.infer_dtype`` may report for an ``object`` array that is
# really numeric. Anything else ("string", "mixed", "decimal", "datetime", ...) is rejected.
_NUMERIC_OBJECT_KINDS = frozenset({"integer", "floating", "mixed-integer-float", "boolean"})

_ARRAY_LIKE_TYPES = (np.ndarray, pd.DataFrame, pd.Series, pd.Index, list, tuple)


class NotFittedError(ValueError):
    """Raised when an estimator is used before ``fit`` has completed successfully."""


# --------------------------------------------------------------------------- #
# Private helpers
# --------------------------------------------------------------------------- #
def _require_array_like(obj, name):
    """Raise ``TypeError`` unless ``obj`` is an array, pandas object, list or tuple."""
    if isinstance(obj, np.generic):
        raise TypeError(f"{name} must be array-like, got a NumPy scalar ({type(obj).__name__}).")
    if isinstance(obj, _ARRAY_LIKE_TYPES) or hasattr(obj, "__array__"):
        return
    raise TypeError(
        f"{name} must be array-like (NumPy array, pandas DataFrame/Series, list or tuple), "
        f"got {type(obj).__name__}."
    )


def _masked_error(name, detail):
    """Build the ``ValueError`` used for every kind of masked input."""
    return ValueError(
        f"{name} {detail}. Masked (missing) values are not supported: remove them "
        "(for example with arr.compressed()) or fill them with real values "
        "(arr.filled(value)) before passing the data."
    )


def _contains_masked_element(seq):
    """Return True if a list/tuple (or one of its rows) holds a masked element.

    Detects ``numpy.ma.masked`` and masked arrays with masked entries, which a plain
    ``numpy.asarray`` would turn into NaN (with a warning) or silently unmask.
    """

    def is_masked(element):
        if element is np.ma.masked:
            return True
        return isinstance(element, np.ma.MaskedArray) and np.ma.count_masked(element) > 0

    for element in seq:
        if is_masked(element):
            return True
        if isinstance(element, (list, tuple)) and any(is_masked(x) for x in element):
            return True
    return False


def _as_ndarray(obj, name, *, as_object=False):
    """Return ``obj`` as an ndarray without converting its dtype (except ragged/list handling).

    With ``as_object=True`` lists and tuples keep their Python element types
    (``numpy.asarray([1, "a"])`` would otherwise coerce everything to text).

    Masked input is handled first: a ``MaskedArray`` with any masked element raises
    ``ValueError``; one without masked elements is returned as its underlying data.
    (``MaskedArray`` subclasses ``ndarray``, so it must be caught before the ndarray branch.)
    """
    if isinstance(obj, np.ma.MaskedArray):
        n_masked = int(np.ma.count_masked(obj))
        if n_masked:
            raise _masked_error(name, f"is a NumPy masked array with {n_masked} masked value(s)")
        return np.ma.getdata(obj)
    if isinstance(obj, (pd.Series, pd.Index)):
        return obj.to_numpy()
    if isinstance(obj, np.ndarray):
        return obj
    if isinstance(obj, (list, tuple)) and _contains_masked_element(obj):
        raise _masked_error(name, "contains masked values (numpy.ma.masked)")
    try:
        if as_object and isinstance(obj, (list, tuple)):
            return np.asarray(obj, dtype=object)
        return np.asarray(obj)
    except ValueError as exc:
        raise ValueError(
            f"{name} could not be converted to a regular array "
            f"(ragged rows or inconsistent shape): {exc}"
        ) from exc


def _position(index):
    """Format an ``argwhere`` row as 'index i' or 'row r, column c'."""
    if len(index) == 1:
        return f"index {int(index[0])}"
    return f"row {int(index[0])}, column {int(index[1])}"


def _check_finite(arr, what):
    """Raise ``ValueError`` if a float array contains NaN or infinity."""
    if np.isfinite(arr).all():
        return
    nan_mask = np.isnan(arr)
    if nan_mask.any():
        first = np.argwhere(nan_mask)[0]
        raise ValueError(
            f"{what} contains NaN ({int(nan_mask.sum())} value(s), first at {_position(first)}). "
            "MLForge does not handle missing values; remove or impute them first."
        )
    inf_mask = np.isinf(arr)
    first = np.argwhere(inf_mask)[0]
    raise ValueError(
        f"{what} contains infinity ({int(inf_mask.sum())} value(s), first at {_position(first)})."
    )


def _to_float64(arr, what):
    """Convert a numeric-valued ndarray to a new C-contiguous float64 array.

    Accepts bool/int/uint/float arrays, and ``object`` arrays only when every element
    is a number or bool. Rejects text, datetimes, complex numbers and missing values
    with ``ValueError``. Finiteness is checked by the caller.
    """
    kind = arr.dtype.kind
    try:
        if kind in "biuf":
            return np.array(arr, dtype=np.float64, order="C", copy=True)
        if kind == "O":
            if pd.isna(arr.ravel()).any():
                raise ValueError(
                    f"{what} contains missing values (None, NaN or pd.NA). "
                    "MLForge does not handle missing values; remove or impute them first."
                )
            inferred = pd.api.types.infer_dtype(arr.ravel(), skipna=False)
            if inferred in _NUMERIC_OBJECT_KINDS:
                return np.array(arr, dtype=np.float64, order="C", copy=True)
            raise ValueError(
                f"{what} contains non-numeric values (inferred type '{inferred}'). "
                "Features and regression targets must be numeric; encode categories first."
            )
    except (OverflowError, TypeError) as exc:
        raise ValueError(f"{what} could not be converted to float64: {exc}") from exc
    if kind in "US":
        raise ValueError(
            f"{what} contains text (dtype {arr.dtype}). "
            "Features and regression targets must be numeric; encode categories first."
        )
    if kind in "Mm":
        raise ValueError(
            f"{what} has a datetime/timedelta dtype ({arr.dtype}), which is not numeric. "
            "Convert it to a numeric feature first."
        )
    if kind == "c":
        raise ValueError(f"{what} has a complex dtype ({arr.dtype}); only real numbers are supported.")
    raise ValueError(f"{what} has an unsupported dtype ({arr.dtype}).")


def _check_1d_float(y, name="y"):
    """Validate a numeric 1-D target and return it as a new float64 array.

    Shared by ``check_y_regression`` and by the regression metrics, so error messages
    can name the offending argument (``y_true``, ``y_pred``, ...).
    """
    _require_array_like(y, name)
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError(f"{name} must have exactly one column, got {y.shape[1]} columns.")
        y = y.iloc[:, 0]
    if isinstance(getattr(y, "dtype", None), pd.CategoricalDtype):
        raise ValueError(f"{name} is categorical; regression targets must be numeric.")
    arr = _as_ndarray(y, name)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    elif arr.ndim != 1:
        raise ValueError(
            f"{name} must be 1-D or a single column of shape (n_samples, 1), "
            f"got shape {arr.shape}. Use {name}.ravel() if you mean a flat vector."
        )
    if arr.shape[0] == 0:
        raise ValueError(f"{name} is empty.")
    out = _to_float64(arr, name)
    _check_finite(out, name)
    return out


def _labels_from_object(arr, name):
    """Convert an ``object`` label array to a typed array based on its element types."""
    if pd.isna(arr).any():
        raise ValueError(
            f"{name} contains missing values (None, NaN or pd.NA); class labels must be present."
        )
    inferred = pd.api.types.infer_dtype(arr, skipna=False)
    try:
        if inferred == "string":
            return arr.astype(str)
        if inferred == "integer":
            return arr.astype(np.int64)
        if inferred == "boolean":
            return arr.astype(bool)
        if inferred in ("floating", "mixed-integer-float"):
            return arr.astype(np.float64)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} labels could not be converted ({inferred}): {exc}") from exc
    raise ValueError(
        f"{name} contains mixed or unsupported label types (inferred '{inferred}'). "
        "Labels must be all strings or all numbers/booleans."
    )


def _check_1d_labels(y, name="y"):
    """Validate class labels and return a new 1-D array with the label type preserved.

    Shared by ``check_y_classification`` and by the classification metrics.
    """
    _require_array_like(y, name)
    if isinstance(y, pd.DataFrame):
        raise ValueError(
            f"{name} must be 1-D, got a DataFrame. Pass a Series or {name}.iloc[:, 0]."
        )
    arr = _as_ndarray(y, name, as_object=True)
    if arr.ndim != 1:
        raise ValueError(
            f"{name} must be 1-D, got shape {arr.shape}. Use {name}.ravel() for a column vector."
        )
    if arr.shape[0] == 0:
        raise ValueError(f"{name} is empty.")
    kind = arr.dtype.kind
    if kind == "O":
        out = _labels_from_object(arr, name)
    elif kind in "biufU":
        out = np.array(arr, copy=True)
    elif kind == "S":
        raise ValueError(f"{name} contains bytes labels; decode them to str first.")
    elif kind in "Mm":
        raise ValueError(f"{name} has a datetime/timedelta dtype ({arr.dtype}); not supported as labels.")
    elif kind == "c":
        raise ValueError(f"{name} has a complex dtype ({arr.dtype}); not supported as labels.")
    else:
        raise ValueError(f"{name} has an unsupported dtype ({arr.dtype}).")
    if out.dtype.kind == "f":
        _check_finite(out, name)
    return out


def _num_samples(obj, name):
    """Return the number of samples (first dimension) of ``obj``."""
    shape = getattr(obj, "shape", None)
    if shape is not None and len(shape) > 0:
        return int(shape[0])
    try:
        return len(obj)
    except TypeError:
        raise TypeError(f"{name} has no length; expected an array-like, got {type(obj).__name__}.") from None


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def check_X(X, *, n_features=None):
    """Validate a feature matrix and return it as a 2-D float64 array.

    Accepts NumPy arrays, pandas DataFrames and nested lists/tuples with bool, integer
    or floating-point values (``object`` arrays only if every element is numeric).
    Boolean values become 0.0/1.0. Nullable pandas dtypes are accepted, but their
    missing values are then rejected. A ``numpy.ma.MaskedArray`` is accepted only if no
    element is masked; it is then treated as its underlying data.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
    n_features : int, optional
        If given, ``X`` must have exactly this many columns (use it at predict time).

    Returns
    -------
    numpy.ndarray
        A new C-contiguous float64 array of shape (n_samples, n_features) that shares
        no memory with ``X``.

    Raises
    ------
    TypeError
        If ``X`` is not array-like (``None``, str, number, dict, ...), or ``n_features``
        is not an integer.
    ValueError
        If ``X`` is not 2-D (1-D input is never reshaped silently), is empty, is ragged,
        has non-numeric columns (text, categories, datetimes, complex numbers), contains
        NaN, infinity or masked values, if ``n_features < 1``, or if the number of columns differs from
        ``n_features``.

    Notes
    -----
    Integers beyond 2**53 lose precision when converted to float64; this is not detected.
    """
    if n_features is not None:
        if isinstance(n_features, (bool, np.bool_)) or not isinstance(n_features, (int, np.integer)):
            raise TypeError(f"n_features must be an int or None, got {type(n_features).__name__}.")
        if n_features < 1:
            raise ValueError(f"n_features must be at least 1, got {int(n_features)}.")

    _require_array_like(X, "X")

    if isinstance(X, pd.DataFrame):
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError(f"X is empty (shape {X.shape}).")
        columns = []
        for i in range(X.shape[1]):
            column = X.iloc[:, i]
            label = f"column {X.columns[i]!r} of X"
            if isinstance(column.dtype, pd.CategoricalDtype):
                raise ValueError(
                    f"{label} is categorical; encode categorical features numerically first."
                )
            columns.append(_to_float64(column.to_numpy(), label))
        out = np.ascontiguousarray(np.column_stack(columns))
    else:
        arr = _as_ndarray(X, "X")
        if arr.ndim != 2:
            if arr.ndim == 1:
                hint = (
                    " Reshape a single feature with X.reshape(-1, 1), "
                    "or a single sample with X.reshape(1, -1)."
                )
            else:
                hint = ""
            raise ValueError(f"X must be 2-D (n_samples, n_features), got {arr.ndim}-D shape {arr.shape}.{hint}")
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"X is empty (shape {arr.shape}).")
        out = _to_float64(arr, "X")

    _check_finite(out, "X")

    if n_features is not None and out.shape[1] != n_features:
        raise ValueError(
            f"X has {out.shape[1]} features, but this estimator expects {int(n_features)}."
        )
    return out


def check_y_regression(y):
    """Validate a regression target and return it as a 1-D float64 array.

    Accepts 1-D input from NumPy, pandas or lists, and column vectors of shape
    (n_samples, 1) (including a one-column DataFrame), which are flattened. A
    ``numpy.ma.MaskedArray`` is accepted only if no element is masked.

    Returns
    -------
    numpy.ndarray
        A new 1-D float64 array that shares no memory with ``y``.

    Raises
    ------
    TypeError
        If ``y`` is not array-like.
    ValueError
        If ``y`` has the wrong shape (a (1, n) row vector is ambiguous and rejected, as is
        any 2-D input with more than one column), is empty, is non-numeric (text,
        categories, datetimes, complex), or contains NaN, infinity or masked values.
    """
    return _check_1d_float(y, "y")


def check_y_classification(y):
    """Validate class labels and return them as a 1-D array with their type preserved.

    Integer, boolean and floating-point labels keep their dtype. String labels are
    returned as a NumPy unicode (``<U``) array. ``object`` arrays and lists are
    converted according to their element types, which must be all strings or all
    numbers/booleans. A ``numpy.ma.MaskedArray`` is accepted only if no element is
    masked; it is then treated as its underlying data.

    Returns
    -------
    numpy.ndarray
        A new 1-D array that shares no memory with ``y``. A single-class ``y`` is valid
        here; whether a classifier can fit on it is up to the classifier.

    Raises
    ------
    TypeError
        If ``y`` is not array-like.
    ValueError
        If ``y`` is not 1-D (a column vector of shape (n, 1) and DataFrames are rejected;
        use ``ravel()``), is empty, contains None/NaN/pd.NA, infinity or masked values, mixes strings
        with numbers, or has a bytes, datetime or complex dtype.
    """
    return _check_1d_labels(y, "y")


def check_consistent_length(X, y):
    """Check that ``X`` and ``y`` contain the same number of samples.

    The number of samples is the first dimension (``shape[0]``, or ``len`` for objects
    without a shape).

    Raises
    ------
    TypeError
        If either argument has no length.
    ValueError
        If the sample counts differ.
    """
    n_x = _num_samples(X, "X")
    n_y = _num_samples(y, "y")
    if n_x != n_y:
        raise ValueError(f"X has {n_x} samples but y has {n_y}.")


def check_is_fitted(est, attrs):
    """Check that ``est`` has the attributes that ``fit`` is supposed to set.

    Parameters
    ----------
    est : object
        The estimator instance.
    attrs : str or sequence of str
        Names of the fitted attributes (by convention they end with an underscore).
        All of them must exist.

    Raises
    ------
    TypeError
        If ``attrs`` is not a string or a list/tuple of strings.
    ValueError
        If ``attrs`` is empty.
    NotFittedError
        If any of the attributes is missing.
    """
    if isinstance(attrs, str):
        names = [attrs]
    elif isinstance(attrs, (list, tuple)):
        names = list(attrs)
        if not all(isinstance(a, str) for a in names):
            raise TypeError("attrs must be a string or a list/tuple of strings.")
    else:
        raise TypeError(f"attrs must be a string or a list/tuple of strings, got {type(attrs).__name__}.")
    if not names:
        raise ValueError("attrs must name at least one attribute.")
    missing = [a for a in names if not hasattr(est, a)]
    if missing:
        raise NotFittedError(
            f"This {type(est).__name__} instance is not fitted yet; call 'fit' first "
            f"(missing attribute(s): {', '.join(missing)})."
        )


def check_random_state(random_state):
    """Turn a seed convention into a ``numpy.random.Generator``.

    Parameters
    ----------
    random_state : None, int or numpy.random.Generator
        ``None`` gives a freshly seeded generator, a non-negative int is used as the
        seed, and an existing ``Generator`` is returned unchanged (it is deliberately
        *not* copied, so callers share its state).

    Raises
    ------
    TypeError
        If ``random_state`` is a bool, float, string, legacy ``RandomState`` or any
        other unsupported type.
    ValueError
        If ``random_state`` is a negative integer.
    """
    if random_state is None:
        return np.random.default_rng()
    if isinstance(random_state, np.random.Generator):
        return random_state
    if isinstance(random_state, (bool, np.bool_)) or not isinstance(random_state, (int, np.integer)):
        raise TypeError(
            "random_state must be None, a non-negative int or a numpy.random.Generator, "
            f"got {type(random_state).__name__}."
        )
    if random_state < 0:
        raise ValueError(f"random_state must be non-negative, got {int(random_state)}.")
    return np.random.default_rng(int(random_state))