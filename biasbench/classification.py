from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import classification_error, diagnose_fit


class NeuralModelSelector:
    """Compare simple, complex, and regularized MLP classifiers."""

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

        X_train_full, self.X_test, y_train_full, self.y_test = train_test_split(
            self.X,
            self.y,
            test_size=0.20,
            stratify=self.y,
            random_state=random_state,
        )

        self.X_train, self.X_cv, self.y_train, self.y_cv = train_test_split(
            X_train_full,
            y_train_full,
            test_size=0.25,
            stratify=y_train_full,
            random_state=random_state,
        )

        dummy = DummyClassifier(strategy="most_frequent")
        dummy.fit(self.X_train, self.y_train)
        self.baseline_cv_error = classification_error(
            self.y_cv,
            dummy.predict(self.X_cv),
        )

        self.results: pd.DataFrame | None = None
        self.best_name: str | None = None
        self._configs = {
            "simple": {"hidden_layer_sizes": (6,), "alpha": 0.0001},
            "complex": {"hidden_layer_sizes": (120, 40), "alpha": 0.0001},
            "regularized": {"hidden_layer_sizes": (120, 40), "alpha": 0.1},
        }

    def _model(self, hidden_layer_sizes, alpha):
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=hidden_layer_sizes,
                        activation="relu",
                        solver="adam",
                        alpha=alpha,
                        learning_rate_init=0.01,
                        max_iter=450,
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=20,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )

    def compare_models(self) -> pd.DataFrame:
        rows = []

        for name, config in self._configs.items():
            model = self._model(**config)
            model.fit(self.X_train, self.y_train)

            train_error = classification_error(
                self.y_train,
                model.predict(self.X_train),
            )
            cv_error = classification_error(
                self.y_cv,
                model.predict(self.X_cv),
            )

            rows.append(
                {
                    "model": name,
                    "hidden_layers": str(config["hidden_layer_sizes"]),
                    "alpha": float(config["alpha"]),
                    "train_error": train_error,
                    "cv_error": cv_error,
                    "generalization_gap": cv_error - train_error,
                    "diagnosis": diagnose_fit(
                        train_error,
                        cv_error,
                        baseline_error=self.baseline_cv_error,
                        gap_ratio_threshold=0.30,
                        high_error_ratio=0.80,
                    ),
                }
            )

        frame = pd.DataFrame(rows).sort_values("cv_error").reset_index(drop=True)
        self.results = frame
        self.best_name = str(frame.iloc[0]["model"])
        return frame

    def alpha_sweep(
        self,
        hidden_layer_sizes=(120, 40),
        alphas=(0.0001, 0.001, 0.01, 0.1, 1.0),
    ) -> pd.DataFrame:
        rows = []

        for alpha in alphas:
            model = self._model(hidden_layer_sizes, float(alpha))
            model.fit(self.X_train, self.y_train)

            train_error = classification_error(
                self.y_train,
                model.predict(self.X_train),
            )
            cv_error = classification_error(
                self.y_cv,
                model.predict(self.X_cv),
            )

            rows.append(
                {
                    "alpha": float(alpha),
                    "train_error": train_error,
                    "cv_error": cv_error,
                    "generalization_gap": cv_error - train_error,
                }
            )

        return pd.DataFrame(rows).sort_values("alpha").reset_index(drop=True)

    def final_evaluation(self, model_name: str | None = None) -> dict:
        if self.results is None:
            self.compare_models()

        model_name = model_name or self.best_name or "simple"
        if model_name not in self._configs:
            raise ValueError(f"Unknown model '{model_name}'.")

        config = self._configs[model_name]
        X_fit = np.vstack([self.X_train, self.X_cv])
        y_fit = np.concatenate([self.y_train, self.y_cv])

        model = self._model(**config)
        model.fit(X_fit, y_fit)

        train_error = classification_error(y_fit, model.predict(X_fit))
        test_error = classification_error(self.y_test, model.predict(self.X_test))

        return {
            "model": model_name,
            "train_error": train_error,
            "test_error": test_error,
            "train_accuracy": 1.0 - train_error,
            "test_accuracy": 1.0 - test_error,
        }

    def plot_comparison(self, filename: str = "nn_model_comparison.png") -> str:
        if self.results is None:
            self.compare_models()

        frame = self.results
        path = self.output_dir / filename
        x = np.arange(len(frame))
        width = 0.35

        plt.figure(figsize=(8, 5))
        plt.bar(x - width / 2, frame["train_error"], width, label="train")
        plt.bar(x + width / 2, frame["cv_error"], width, label="cross-validation")
        plt.xticks(x, frame["model"])
        plt.ylabel("Classification error")
        plt.title("Neural Network Complexity Comparison")
        plt.legend()
        plt.tight_layout()
        plt.savefig(path, dpi=160, bbox_inches="tight")
        plt.close()

        return str(path)
