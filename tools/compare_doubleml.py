"""Optional numerical check against DoubleMLIRM with identical out-of-fold inputs."""

import doubleml as dml
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression

import doe4all as doe


def compare():
    data = doe.simulate_adoption(seed=807)
    result = doe.crossfit_aipw(
        data.output, data[["experience"]], data.adopted, n_folds=5, seed=42
    )
    sample = dml.DoubleMLData(
        data, y_col="output", d_cols="adopted", x_cols=["experience"]
    )
    model = dml.DoubleMLIRM(
        sample,
        ml_g=LinearRegression(),
        ml_m=LogisticRegression(),
        score="ATE",
        n_folds=5,
        normalize_ipw=False,
        draw_sample_splitting=False,
    )
    folds = result.folds
    model.set_sample_splitting(
        [(np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in range(5)]
    )
    predictions = dict(
        ml_g0=result.mu0[:, None],
        ml_g1=result.mu1[:, None],
        ml_m=result.scores[:, None],
    )
    model.fit(external_predictions={"adopted": predictions})
    np.testing.assert_allclose(model.psi[:, 0, 0], result.influence, atol=1e-11)
    np.testing.assert_allclose(
        [model.coef[0], model.se[0]], [result.estimate, result.se], atol=1e-11, rtol=0
    )
    print(
        f"DoubleML {dml.__version__}, ATE {result.estimate:.10f}, SE {result.se:.10f}"
    )
    print(
        "Largest absolute score difference",
        np.abs(model.psi[:, 0, 0] - result.influence).max(),
    )


if __name__ == "__main__":
    compare()
