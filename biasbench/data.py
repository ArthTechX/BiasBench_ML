from __future__ import annotations

import numpy as np
from sklearn.datasets import make_classification


def make_regression_data(
    n_samples: int = 180,
    noise: float = 4.0,
    random_state: int = 42,
):
    """Generate a nonlinear one-feature regression problem with a cubic signal."""
    if n_samples < 30:
        raise ValueError("n_samples must be at least 30.")
    if noise < 0:
        raise ValueError("noise cannot be negative.")

    rng = np.random.default_rng(random_state)
    x = rng.uniform(-3.5, 3.5, n_samples)
    y_clean = 1.5 * x**3 - 2.0 * x**2 + 1.2 * x + 6.0
    y = y_clean + rng.normal(0, noise, n_samples)

    order = np.argsort(x)
    return x.reshape(-1, 1), y, x[order], y_clean[order]


def make_classification_data(
    n_samples: int = 700,
    random_state: int = 42,
):
    """Generate a three-class nonlinear classification problem."""
    if n_samples < 100:
        raise ValueError("n_samples must be at least 100.")

    return make_classification(
        n_samples=n_samples,
        n_features=12,
        n_informative=8,
        n_redundant=2,
        n_repeated=0,
        n_classes=3,
        n_clusters_per_class=2,
        class_sep=1.1,
        flip_y=0.05,
        random_state=random_state,
    )
