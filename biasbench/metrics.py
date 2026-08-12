from __future__ import annotations

from typing import Literal

import numpy as np


def regression_error(y_true, y_pred) -> float:
    """Return mean squared error using the same 1/(2m) convention as the course notebook."""
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and have equal length.")

    return float(np.mean((y_pred - y_true) ** 2) / 2.0)


def classification_error(y_true, y_pred) -> float:
    """Return the fraction of incorrect class predictions."""
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and have equal length.")

    return float(np.mean(y_true != y_pred))


def diagnose_fit(
    train_error: float,
    cv_error: float,
    baseline_error: float | None = None,
    gap_ratio_threshold: float = 0.35,
    high_error_ratio: float = 0.75,
) -> Literal["high_bias", "high_variance", "good_fit"]:
    """
    Heuristically classify a model as high bias, high variance, or good fit.

    baseline_error can represent a simple predictor's CV error. If omitted, the
    diagnosis uses only the train/CV gap.
    """
    if train_error < 0 or cv_error < 0:
        raise ValueError("Errors cannot be negative.")

    eps = 1e-12
    gap_ratio = max(cv_error - train_error, 0.0) / max(cv_error, eps)

    if gap_ratio >= gap_ratio_threshold:
        return "high_variance"

    if baseline_error is not None:
        if baseline_error < 0:
            raise ValueError("baseline_error cannot be negative.")
        if cv_error >= baseline_error * high_error_ratio:
            return "high_bias"

    return "good_fit"
