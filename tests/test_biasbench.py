import numpy as np

from biasbench.data import make_regression_data
from biasbench.metrics import classification_error, diagnose_fit, regression_error
from biasbench.regression import PolynomialModelSelector


def test_regression_error_matches_assignment_definition():
    y = np.array([2.3, 4.1])
    yhat = np.array([2.4, 4.2])
    expected = (((0.1 ** 2) + (0.1 ** 2)) / (2 * 2))
    assert np.isclose(regression_error(y, yhat), expected)


def test_classification_error():
    y = np.array([0, 1, 2, 1])
    yhat = np.array([0, 0, 2, 1])
    assert classification_error(y, yhat) == 0.25


def test_diagnose_variance():
    assert diagnose_fit(0.05, 0.30) == "high_variance"


def test_degree_sweep_selects_valid_degree(tmp_path):
    X, y, _, _ = make_regression_data(n_samples=100, noise=2.0, random_state=7)
    selector = PolynomialModelSelector(X, y, output_dir=tmp_path, random_state=7)
    result = selector.sweep_degrees(range(1, 7))
    assert selector.best_degree in set(result["degree"])
    assert len(result) == 6
    assert {"train_error", "cv_error", "diagnosis"}.issubset(result.columns)


def test_regularization_sweep(tmp_path):
    X, y, _, _ = make_regression_data(n_samples=100, noise=3.0, random_state=9)
    selector = PolynomialModelSelector(X, y, output_dir=tmp_path, random_state=9)
    selector.sweep_degrees(range(1, 7))
    result = selector.sweep_regularization(alphas=(0.0, 0.01, 0.1, 1.0))
    assert len(result) == 4
    assert selector.best_alpha in set(result["alpha"])


def test_learning_curve_and_plot(tmp_path):
    X, y, _, _ = make_regression_data(n_samples=120, noise=2.0, random_state=10)
    selector = PolynomialModelSelector(X, y, output_dir=tmp_path, random_state=10)
    selector.sweep_degrees(range(1, 6))
    curve = selector.learning_curve()
    assert len(curve) >= 4

    path = selector.plot_degree_sweep()
    assert __import__("pathlib").Path(path).exists()
