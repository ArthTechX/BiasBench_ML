from biasbench.classification import NeuralModelSelector
from biasbench.data import make_classification_data, make_regression_data
from biasbench.regression import PolynomialModelSelector
from biasbench.reporting import build_project_summary


if __name__ == "__main__":
    Xr, yr, _, _ = make_regression_data()
    reg = PolynomialModelSelector(Xr, yr)
    print("\nPolynomial degree sweep")
    print(reg.sweep_degrees().round(4))
    print("\nRegularization sweep")
    print(reg.sweep_regularization().round(4))
    print("\nRegression test result")
    print(reg.final_evaluation())

    Xc, yc = make_classification_data()
    neural = NeuralModelSelector(Xc, yc)
    print("\nNeural model comparison")
    print(neural.compare_models().round(4))
    print("\nClassification test result")
    print(neural.final_evaluation())

    reg.plot_degree_sweep()
    reg.plot_regularization_sweep()
    reg.plot_learning_curve()
    neural.plot_comparison()

    print("\nSummary:", build_project_summary(reg, neural))
