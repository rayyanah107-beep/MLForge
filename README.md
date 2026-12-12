# MLForge

A machine learning library built from scratch with NumPy and Pandas, developed for
CyberLabs Winter of Code 9.0 (Machine Learning Division).

No pre-built machine learning library (scikit-learn, PyTorch, TensorFlow, ...) is used to
implement the algorithms. `tests/test_restrictions.py` enforces this for the library source.

## Status

Milestone M0 (project setup) only. No algorithms are implemented yet.

| Component | Status |
|---|---|
| Packaging, test setup | M0 |
| Input validation, preprocessing, metrics | planned (M1) |
| Linear, polynomial, logistic regression | planned (M2) |
| Dynamic neural network | planned (M3) |
| K-nearest neighbors, K-means, decision tree classifier | planned (M4) |
| Optional: decision tree regressor, optimizers, batch normalization, dropout | not started |

## Layout

```text
src/mlforge/   library code (utils, preprocessing, metrics, linear_model,
               neural_network, optim, tree, neighbors, cluster)
tests/         pytest test suite
notebooks/     demonstration notebooks
kaggle/        competition code
docs/          reports and documentation
```

## Setup (Windows PowerShell, from the repository root, virtual environment active)

```powershell
python -m pip install -e ".[dev]"
python -m pytest
```

Dependencies are declared only in `pyproject.toml`:
runtime (`numpy`, `pandas`), `dev` (`pytest`) and `notebooks` (`notebook`, `matplotlib`).
`requirements.txt` just installs the project in editable mode with the `dev` extras.
Notebook dependencies are installed separately: `python -m pip install -e ".[notebooks]"`.

## Compatibility

The initial development environment is Windows 11 with Python 3.14,
NumPy 2.5.5 and Pandas 3.1.2.

Compatibility with Python 3.14 will be verified locally during M0.
The minimum supported versions declared in `pyproject.toml`
have not yet been independently tested.

## License

MIT, see `LICENSE`.
