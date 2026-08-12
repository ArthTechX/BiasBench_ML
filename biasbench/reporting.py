from __future__ import annotations

import json
from pathlib import Path


def build_project_summary(
    regression_selector,
    neural_selector,
    output_dir: str | Path = "artifacts",
    filename: str = "model_selection_summary.json",
) -> str:
    """Export one compact summary covering regression and classification experiments."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if regression_selector.degree_results is None:
        regression_selector.sweep_degrees()
    if regression_selector.alpha_results is None:
        regression_selector.sweep_regularization()
    if neural_selector.results is None:
        neural_selector.compare_models()

    payload = {
        "regression": {
            "best_degree": regression_selector.best_degree,
            "best_alpha": regression_selector.best_alpha,
            "test": regression_selector.final_evaluation(),
        },
        "classification": {
            "best_model": neural_selector.best_name,
            "test": neural_selector.final_evaluation(),
        },
    }

    path = output_dir / filename
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return str(path)
