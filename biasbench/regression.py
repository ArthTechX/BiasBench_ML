from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .metrics import diagnose_fit, regression_error


class PolynomialModelSelector:
    """Bias/variance diagnostics for polynomial Ridge regression."""

    def __init__(
        self,
        X,
        y,
        output_dir: str | Path = "artifacts",
        random_state: int = 42,
    ) -> None:
        self.X = np.asarray(X)
        self.y = np.asarray(y).reshape(-1)
        self.random_state = random_state
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if self.X.ndim != 2 or len(self.X) != len(self.y):
            raise ValueError("X must be 2D and have the same number of rows as y.")

        X_train_full, self.X_test, y_train_full, self.y_test = train_test_split(
            self.X,
            self.y,
            test_size=0.20,
            random_state=random_state,
        )

        self.X_train, self.X_cv, self.y_train, self.y_cv = train_test_split(
            X_train_full,
            y_train_full,
            test_size=0.25,
            random_state=random_state,
        )

        dummy = DummyRegressor(strategy="mean")
        dummy.fit(self.X_train, self.y_train)
        self.baseline_cv_error = regression_error(
            self.y_cv, dummy.predict(self.X_cv)
        )

        self.degree_results: pd.DataFrame | None = None
        self.alpha_results: pd.DataFrame | None = None
        self.best_degree: int | None = None
        self.best_alpha: float | None = None

    @staticmethod
    def _pipeline(degree: int, alpha: float) -> Pipeline:
        if degree < 1:
            raise ValueError("degree must be >= 1.")
        if alpha < 0:
            raise ValueError("alpha cannot be negative.")

        return Pipeline(
            [
                ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
                ("scale", StandardScaler()),
                ("ridge", Ridge(alpha=alpha)),
            ]
        )

    def sweep_degrees(
        self,
        degrees=range(1, 11),
        alpha: float = 0.0,
    ) -> pd.DataFrame:
        rows = []

        for degree in degrees:
            model = self._pipeline(int(degree), alpha)
            model.fit(self.X_train, self.y_train)

            train_error = regression_error(
                self.y_train, model.predict(self.X_train)
            )
            cv_error = regression_error(self.y_cv, model.predict(self.X_cv))

            rows.append(
                {
                    "degree": int(degree),
                    "alpha": float(alpha),
                    "train_error": train_error,
                    "cv_error": cv_error,
                    "generalization_gap": cv_error - train_error,
                    "diagnosis": diagnose_fit(
                        train_error,
                        cv_error,
                        baseline_error=self.baseline_cv_error,
                    ),
                }
            )

        frame = pd.DataFrame(rows).sort_values("degree").reset_index(drop=True)
        self.degree_results = frame
        self.best_degree = int(frame.loc[frame["cv_error"].idxmin(), "degree"])
        return frame

    def sweep_regularization(
        self,
        degree: int | None = None,
        alphas=(0.0, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0),
    ) -> pd.DataFrame:
        if degree is None:
            degree = self.best_degree or 10

        rows = []
        for alpha in alphas:
            model = self._pipeline(int(degree), float(alpha))
            model.fit(self.X_train, self.y_train)

            train_error = regression_error(
                self.y_train, model.predict(self.X_train)
            )
            cv_error = regression_error(self.y_cv, model.predict(self.X_cv))

            rows.append(
                {
                    "degree": int(degree),
                    "alpha": float(alpha),
                    "train_error": train_error,
                    "cv_error": cv_error,
                    "generalization_gap": cv_error - train_error,
                    "diagnosis": diagnose_fit(
                        train_error,
                        cv_error,
                        baseline_error=self.baseline_cv_error,
                    ),
                }
            )

        frame = pd.DataFrame(rows).sort_values("alpha").reset_index(drop=True)
        self.alpha_results = frame
        self.best_alpha = float(frame.loc[frame["cv_error"].idxmin(), "alpha"])
        return frame

    def learning_curve(
        self,
        degree: int | None = None,
        alpha: float | None = None,
        fractions=(0.2, 0.35, 0.5, 0.65, 0.8, 1.0),
    ) -> pd.DataFrame:
        degree = degree or self.best_degree or 3
        alpha = self.best_alpha if alpha is None else alpha
        alpha = 0.0 if alpha is None else alpha

        rows = []
        n = len(self.X_train)

        for fraction in fractions:
            size = max(10, int(n * fraction))
            size = min(size, n)

            model = self._pipeline(int(degree), float(alpha))
            model.fit(self.X_train[:size], self.y_train[:size])

            rows.append(
                {
                    "train_size": int(size),
                    "train_error": regression_error(
                        self.y_train[:size],
                        model.predict(self.X_train[:size]),
                    ),
                    "cv_error": regression_error(
                        self.y_cv,
                        model.predict(self.X_cv),
                    ),
                }
            )

        return pd.DataFrame(rows).drop_duplicates("train_size")

    def final_evaluation(
        self,
        degree: int | None = None,
        alpha: float | None = None,
    ) -> dict:
        degree = degree or self.best_degree or 3
        alpha = self.best_alpha if alpha is None else alpha
        alpha = 0.0 if alpha is None else alpha

        X_fit = np.vstack([self.X_train, self.X_cv])
        y_fit = np.concatenate([self.y_train, self.y_cv])

        model = self._pipeline(int(degree), float(alpha))
        model.fit(X_fit, y_fit)

        train_error = regression_error(y_fit, model.predict(X_fit))
        test_error = regression_error(self.y_test, model.predict(self.X_test))

        return {
            "degree": int(degree),
            "alpha": float(alpha),
            "train_error": train_error,
            "test_error": test_error,
            "generalization_gap": test_error - train_error,
        }

    def plot_degree_sweep(self, filename: str = "degree_sweep.png") -> str:
        if self.degree_results is None:
            self.sweep_degrees()

        frame = self.degree_results
        path = self.output_dir / filename

        plt.figure(figsize=(8, 5))
        plt.plot(frame["degree"], frame["train_error"], marker="o", label="train")
        plt.plot(frame["degree"], frame["cv_error"], marker="o", label="cross-validation")
        plt.xlabel("Polynomial degree")
        plt.ylabel("Error (MSE / 2)")
        plt.title("Bias–Variance vs Polynomial Degree")
        plt.legend()
        plt.tight_layout()
        plt.savefig(path, dpi=160, bbox_inches="tight")
        plt.close()

        return str(path)

    def plot_regularization_sweep(
        self,
        filename: str = "regularization_sweep.png",
    ) -> str:
        if self.alpha_results is None:
            self.sweep_regularization()

        frame = self.alpha_results
        path = self.output_dir / filename

        safe_alpha = frame["alpha"].replace(0, 1e-6)

        plt.figure(figsize=(8, 5))
        plt.semilogx(safe_alpha, frame["train_error"], marker="o", label="train")
        plt.semilogx(safe_alpha, frame["cv_error"], marker="o", label="cross-validation")
        plt.xlabel("Ridge alpha")
        plt.ylabel("Error (MSE / 2)")
        plt.title("Regularization Selection")
        plt.legend()
        plt.tight_layout()
        plt.savefig(path, dpi=160, bbox_inches="tight")
        plt.close()

        return str(path)

    def plot_learning_curve(
        self,
        filename: str = "learning_curve.png",
    ) -> str:
        frame = self.learning_curve()
        path = self.output_dir / filename

        plt.figure(figsize=(8, 5))
        plt.plot(frame["train_size"], frame["train_error"], marker="o", label="train")
        plt.plot(frame["train_size"], frame["cv_error"], marker="o", label="cross-validation")
        plt.xlabel("Training examples")
        plt.ylabel("Error (MSE / 2)")
        plt.title("Learning Curve")
        plt.legend()
        plt.tight_layout()
        plt.savefig(path, dpi=160, bbox_inches="tight")
        plt.close()

        return str(path)

    def export_report(self, filename: str = "regression_report.json") -> str:
        if self.degree_results is None:
            self.sweep_degrees()
        if self.alpha_results is None:
            self.sweep_regularization()

        report = {
            "baseline_cv_error": self.baseline_cv_error,
            "best_degree": self.best_degree,
            "best_alpha": self.best_alpha,
            "final_evaluation": self.final_evaluation(),
            "degree_sweep": self.degree_results.to_dict(orient="records"),
            "regularization_sweep": self.alpha_results.to_dict(orient="records"),
            "learning_curve": self.learning_curve().to_dict(orient="records"),
        }

        path = self.output_dir / filename
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return str(path)
