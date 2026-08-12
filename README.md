# BiasBench ML — Model Selection & Generalization Toolkit

BiasBench ML is a portfolio project inspired by the shared **“Advice for Applying Machine Learning”** assignment notebook.

The source notebook focuses on:
- train / cross-validation / test splits,
- regression error using the `1/(2m)` mean-squared-error convention,
- classification error,
- bias and variance,
- polynomial model complexity,
- regularization,
- learning curves,
- simple vs. complex neural networks,
- and selecting hyperparameters using cross-validation before evaluating once on the test set.

BiasBench turns those ideas into a reusable model-diagnostics toolkit.

## What the project does

### 1. Polynomial regression diagnostics
BiasBench creates a nonlinear regression dataset and:
- sweeps polynomial degree,
- records training and cross-validation error,
- measures the generalization gap,
- labels models with a simple **high-bias / high-variance / good-fit** diagnostic,
- tunes Ridge regularization,
- builds a learning curve,
- chooses hyperparameters using cross-validation,
- and evaluates the chosen model once on the held-out test set.

### 2. Neural-network model selection
For classification it:
- creates a multi-class dataset,
- compares simple, complex, and regularized MLP classifiers,
- computes train/CV classification error,
- identifies the best model from CV performance,
- and performs a final held-out test evaluation.

### 3. Reproducible artifacts
The project generates:
- polynomial-degree sweep plot,
- regularization sweep plot,
- learning curve,
- neural-network comparison plot,
- and JSON model-selection reports.

## Why this is a portfolio project rather than a copied assignment

The shared notebook teaches individual exercises and visual demonstrations. This repository adds:
- reusable Python classes,
- automated hyperparameter sweeps,
- automated fit diagnosis,
- model selection logic,
- report export,
- CLI execution,
- self-contained synthetic data generators,
- unit tests,
- and a clean Google Colab workflow.

No course helper modules such as `assigment_utils` or `public_tests_a1` are needed.

## Architecture

```text
                 BiasBench ML
                      |
         +------------+-------------+
         |                          |
  Regression workflow        Classification workflow
         |                          |
 train / CV / test            train / CV / test
         |                          |
 polynomial degree sweep      simple / complex / regularized MLP
         |                          |
 Ridge alpha sweep            classification error
         |                          |
 learning curve               CV model selection
         +------------+-------------+
                      |
               held-out test
                      |
                 JSON + plots
```

## Google Colab

Open:

```text
notebooks/BiasBench_ML_Colab.ipynb
```

Then run the cells from top to bottom.

The project does **not** require an API key.

## Local setup

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
# source .venv/bin/activate

pip install -r requirements.txt
pytest -q
python cli.py
```

## Project structure

```text
BiasBench_ML/
├── biasbench/
│   ├── __init__.py
│   ├── data.py
│   ├── metrics.py
│   ├── regression.py
│   ├── classification.py
│   └── reporting.py
├── notebooks/
│   └── BiasBench_ML_Colab.ipynb
├── tests/
│   └── test_biasbench.py
├── artifacts/
├── cli.py
├── README.md
├── requirements.txt
├── pyproject.toml
└── .gitignore
```

## Resume wording

### BiasBench ML — Model Selection & Generalization Toolkit | Python, scikit-learn, NumPy, Pandas

- Built an automated ML diagnostics toolkit to evaluate bias–variance trade-offs using train/CV/test splits, polynomial-complexity sweeps, Ridge regularization, learning curves, and held-out test evaluation.
- Implemented reusable regression and neural-network model-selection pipelines with generalization-gap diagnostics, cross-validation-based hyperparameter selection, visualization, JSON reporting, and unit tests.

Use the bullets only after you have run the project and can explain the implementation.

## Interview topics to know

Be prepared to explain:
- why the test set should not be repeatedly used for model selection,
- why low training error but much higher CV error suggests high variance,
- why both high training and CV error can indicate high bias,
- how regularization changes model complexity,
- how a learning curve can indicate whether more data is likely to help,
- why polynomial degree is a complexity hyperparameter,
- how classification error differs from regression error,
- and why the final test result is measured only after choosing the model from CV results.

## Attribution

This project is an original extension of concepts from the uploaded machine-learning assignment notebook. The reusable diagnostics classes, automated selection logic, synthetic data generators, reporting, CLI, tests, and project packaging are newly implemented.
