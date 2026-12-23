import numpy as np
import pandas as pd
import pytest
from bege_current import (
    BEGE,
    ConstantBEGE,
    BadGoodBEGE,
    InflationDeflationBEGE,
    FullBEGE,
    BEGEEGARCH,
    ARXMean,
    ZeroMean,
    BEGEDistribution,
    DifferentialEvolution,
    compare_results,
)
from bege_current.datasets import (
    load_quarterly_inflation,
    inflation_model,
    archived_parameters,
)


@pytest.mark.parametrize(
    "spec",
    [ConstantBEGE(), BadGoodBEGE(), InflationDeflationBEGE(), FullBEGE(), BEGEEGARCH()],
)
def test_filter_matches_step(spec):
    u = np.array([0.2, -0.4, 0.8, 0.0, -0.2])
    a = spec.starting_values(u)
    states = spec.filter(u, a)
    current = spec.initial(a)
    for i in range(len(u)):
        np.testing.assert_allclose(current, states[i], rtol=1e-12)
        current = spec.step(current, u[i], a)


def test_nested_restrictions():
    u = np.array([0.2, -0.7, 0.4])
    np.testing.assert_allclose(
        BadGoodBEGE().filter(u, [0.2, 0.1, 0.7, 0.6, 0.1, 0.2, 0.5, 0.3]),
        FullBEGE().filter(u, [0.2, 0.1, 0.7, 0.6, 0.1, 0.1, 0.2, 0.2, 0.5, 0.3]),
    )
    np.testing.assert_allclose(
        InflationDeflationBEGE().filter(u, [0.2, 0.1, 0.7, 0.6, 0.1, 0.2, 0.5, 0.3]),
        FullBEGE().filter(u, [0.2, 0.1, 0.7, 0.6, 0.1, 0, 0, 0.2, 0.5, 0.3]),
    )


def test_initialization_and_moments():
    spec = BadGoodBEGE()
    a = np.array([0.3, 0.2, 0.7, 0.6, 0.1, 0.2, 0.5, 0.3])
    np.testing.assert_allclose(spec.initial(a), [1.5, 1.0])
    m = BEGEDistribution.moments(2, 1, 0.5, 0.25)
    assert m["variance"] == 0.5625
    np.testing.assert_allclose(m["skewness"], 2 * (2 * 0.5**3 - 0.25**3) / 0.5625**1.5)
    assert m["kurtosis"] == 3 + m["excess_kurtosis"]


@pytest.mark.parametrize(
    "spec", ["constant", "badgood", "inflationdeflation", "full", "egarch"]
)
def test_archive_paths(spec):
    model = inflation_model(spec, "ARX(1,1)")
    a = archived_parameters(spec, "ARX(1,1)")
    frame = model.evaluate(a)
    assert len(frame) == 230
    # An independent transcription of the source recurrence.
    u = frame.residual.to_numpy()
    P = a["sigma_p"]
    N = a["sigma_n"]
    if spec == "constant":
        np.testing.assert_allclose(frame.p, a["p_bar"])
        return
    if spec == "egarch":
        state = np.exp(
            [a["omega_p"] / (1 - a["beta_p"]), a["omega_n"] / (1 - a["beta_n"])]
        )
    else:
        if spec == "badgood":
            fp = [a["phi_p"], a["phi_p"]]
            fn = [a["phi_n"], a["phi_n"]]
        elif spec == "inflationdeflation":
            fp = [a["phi_p_plus"], 0]
            fn = [0, a["phi_n_minus"]]
        else:
            fp = [a["phi_p_plus"], a["phi_p_minus"]]
            fn = [a["phi_n_plus"], a["phi_n_minus"]]
        state = np.array(
            [
                a["p0"] / (1 - a["rho_p"] - sum(fp) / 2),
                a["n0"] / (1 - a["rho_n"] - sum(fn) / 2),
            ]
        )
    for t, row in enumerate(frame.itertuples()):
        np.testing.assert_allclose(state, [row.p, row.n], rtol=1e-11)
        if spec == "egarch":
            z = u[t] / np.sqrt(P * P * state[0] + N * N * state[1])
            state = np.exp(
                [
                    np.clip(
                        a["omega_" + j]
                        + a["beta_" + j] * np.log(s)
                        + a["alpha_" + j] * (abs(z) - np.sqrt(2 / np.pi))
                        + a["gamma_" + j] * z,
                        np.log(1e-4),
                        50,
                    )
                    for j, s in zip("pn", state)
                ]
            )
        else:
            sign = int(u[t] <= 0)
            state = np.maximum(
                [
                    a["p0"] + a["rho_p"] * state[0] + fp[sign] * u[t] ** 2 / (2 * P**2),
                    a["n0"] + a["rho_n"] * state[1] + fn[sign] * u[t] ** 2 / (2 * N**2),
                ],
                1e-4,
            )


def test_data_and_mean_alignment():
    d = load_quarterly_inflation()
    assert (
        len(d) == 230 and str(d.index[0]) == "1969Q2" and str(d.index[-1]) == "2026Q3"
    )
    m = inflation_model("constant", "Forecast")
    f = m.fix({"p_bar": 2, "n_bar": 1, "sigma_p": 0.5, "sigma_n": 0.3})
    np.testing.assert_allclose(f.residuals, d.Inflation - d.SPF)
    pd.testing.assert_series_equal(f.conditional_kurtosis, f.paths["kurtosis"])
    with pytest.raises(ValueError):
        BEGE(d.Inflation, mean=ARXMean(), x=d.SPF.iloc[::-1])
    with pytest.raises(ValueError):
        ZeroMean().design(np.ones(3), x=np.ones(3))


def test_simulation_mean_reproducibility_and_refilter():
    m = BEGE(np.zeros(8), volatility=FullBEGE(), mean=ARXMean(1))
    a = np.array([0.1, 0.2, 0.4, 0.3, 0.6, 0.5, 0.1, 0.2, 0.2, 0.1, 0.4, 0.3])
    sim = m.simulate(a, 200, burn=0, seed=55)
    again = m.simulate(a, 200, burn=0, seed=55)
    pd.testing.assert_frame_equal(sim.paths, again.paths)
    lags = np.r_[0.0, sim.data.to_numpy()[:-1]][:, None]
    fit_model = BEGE(sim.data, volatility=FullBEGE(), mean=ARXMean(1), lagged=lags)
    evaluated = fit_model.evaluate(a)
    np.testing.assert_allclose(
        evaluated[["p", "n", "mean"]], sim.paths[["p", "n", "mean"]], rtol=1e-12
    )


def test_de_and_local_result_contract():
    template = BEGE(np.zeros(4), volatility=ConstantBEGE(), mean=ZeroMean())
    data = template.simulate([3.0, 1.5, 0.4, 0.3], 60, burn=10, seed=8).data
    m = BEGE(data, volatility=ConstantBEGE(), mean=ZeroMean())
    initial = m.log_likelihood(m.starting_values())
    local = m.fit(maxiter=3)
    assert local.loglikelihood >= initial - 1e-8
    assert len(local.conditional_variance) == 60
    assert "Log likelihood" in str(local.summary())
    assert "<table" in local.summary().as_html()
    opts = DifferentialEvolution(maxiter=1, popsize=3, seed=20, polish=False)
    de = m.fit(optimizer=opts)
    assert de.loglikelihood >= initial - 1e-8
    assert de.attempts[0].nfev > 0
    comparison = compare_results({"local": local, "de": de})
    assert comparison.shape[0] == 2
    pd.testing.assert_frame_equal(m.evaluate(local.params), local.paths)
    other = BEGE(data + 1, volatility="constant", mean=ZeroMean()).fix(local.params)
    with pytest.raises(ValueError, match="identical observations"):
        compare_results({"local": local, "different": other})


def test_upper_bound_at_extreme_shape():
    from bege_current.estimation.distribution import gamma_peak_log

    bound = gamma_peak_log(np.array([np.exp(50)]), 2.0)
    np.testing.assert_allclose(
        bound, -0.5 * np.log(2 * np.pi * np.exp(50)) - np.log(2), rtol=1e-12
    )


def test_constraint_and_invalid_inputs():
    with pytest.raises(ValueError):
        BadGoodBEGE().filter(np.ones(4), [0.1, 0.1, 0.9, 0.9, 0.2, 0.2, 0.5, 0.5])
    with pytest.raises(ValueError):
        ConstantBEGE().filter(np.ones(4), [0, 1, 0.5, 0.5])
    with pytest.raises(ValueError):
        BEGE(np.array([np.nan]))
    m = BEGE(np.ones(5), volatility="constant")
    with pytest.raises(ValueError):
        m.simulate(m.starting_values(), nobs=-1)


def test_numerical_covariance_against_gaussian_location_formula():
    """Check the generic inference machinery against an independent closed form."""
    from types import SimpleNamespace
    from scipy.optimize import OptimizeResult
    from bege_current.evaluation import BEGEResult

    y = np.array([-2.0, -1.0, 0.0, 1.0, 3.0])

    class GaussianLocation:
        parameter_names = ("mean",)
        volatility = SimpleNamespace(shape_floor=1e-4)

        def evaluate(self, a):
            return pd.DataFrame(
                {
                    "log_density": -0.5 * (y - a[0]) ** 2 - 0.5 * np.log(2 * np.pi),
                    "p": 2.0,
                    "n": 2.0,
                    "uncentered_difference": 1.0,
                    "volatility": 1.0,
                }
            )

    model = GaussianLocation()
    a = np.array([y.mean()])
    result = BEGEResult(
        model,
        a,
        model.evaluate(a),
        OptimizeResult(success=True),
        0.0,
        [],
        [(-10.0, 10.0)],
    )
    # The default relative step, 1e-5, resolves sharply curved BEGE
    # likelihoods; on this quadratic its roundoff error is about 4e-6.
    result.inference("observed")
    np.testing.assert_allclose(result.covariance.iloc[0, 0], 1 / len(y), rtol=1e-5)
    result.inference("robust")
    np.testing.assert_allclose(
        result.covariance.iloc[0, 0],
        np.sum((y - y.mean()) ** 2) / len(y) ** 2,
        rtol=1e-5,
    )
    result.inference("observed", step=1e-4)
    np.testing.assert_allclose(result.covariance.iloc[0, 0], 1 / len(y), rtol=1e-6)
    result.optimizer_result.success = False
    with pytest.raises(ValueError, match="converged"):
        result.inference()


def test_distribution_pdf_and_iid_sampling():
    distribution = BEGEDistribution()
    x = np.array([-2.0, -0.3, 0.0, 0.4, 2.0])
    # Equal exponential shocks give a Laplace density with known variance.
    np.testing.assert_allclose(
        distribution.pdf(x, 1.0, 1.0, 0.5, 0.5), np.exp(-2 * abs(x)), rtol=1e-12
    )
    draws = distribution.simulate(
        1.0, 1.0, 0.5, 0.5, np.random.default_rng(321), size=50000
    )
    assert draws.shape == (50000,)
    assert abs(draws.mean()) < 0.015
    assert abs(draws.var() - 0.5) < 0.025
    with pytest.raises(ValueError, match="positive"):
        distribution.simulate(-1.0, 1.0, 0.5, 0.5, np.random.default_rng(1), size=10)
