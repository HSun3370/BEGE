"""The guided workflow: load data, specify, estimate, report, analyze, extend."""

import bege_current.api as bg
import numpy as np
import pandas as pd
import pytest
from bege_current.datasets import archived_parameters, inflation_model


@pytest.fixture(scope="module")
def presample():
    return bg.datasets.load_quarterly_inflation(presample=True)


def test_load_timeseries_reads_dates_and_frequencies(tmp_path):
    path = tmp_path / "monthly.csv"
    pd.DataFrame(
        {"date": pd.date_range("2001-01-31", periods=6, freq="ME").strftime("%Y-%m-%d"),
         "y": np.arange(6.0)}
    ).iloc[::-1].to_csv(path, index=False)
    frame = bg.load_timeseries(path, freq="M")
    assert isinstance(frame.index, pd.PeriodIndex)
    assert str(frame.index[0]) == "2001-01" and frame.index.is_monotonic_increasing
    assert bg.tsa.frequency_name(frame.index) == "Monthly"

    quarterly = bg.load_timeseries(bg.datasets.file_path(), date="Date", freq="Q")
    pd.testing.assert_frame_equal(
        quarterly, bg.datasets.load_quarterly_inflation(), check_names=False
    )
    daily = bg.tsa.set_time_index(np.arange(5.0), first_date="2020-01-01", freq="D")
    assert isinstance(daily.index, pd.DatetimeIndex)
    annual = bg.tsa.set_time_index([1.0, 2.0], dates=[1990, 1991])
    assert str(annual.index[1]) == "1991"
    with pytest.raises(ValueError, match="duplicate"):
        bg.tsa.set_time_index([1.0, 2.0], dates=["2000Q1", "2000Q1"], freq="Q")


def test_dataframe_columns_exog_lags_and_presample_reproduce_archive(presample):
    for mean, (lags, exog_lags) in {"ARX(1,1)": (1, None), "ARX(2,2)": (2, 1)}.items():
        model = bg.BEGE(
            presample,
            endog="Inflation",
            exog="SPF",
            lags=lags,
            exog_lags=exog_lags,
            volatility="gjr",
            start="1969Q2",
        )
        reference = inflation_model("full", mean)
        parameters = archived_parameters("full", mean)
        assert model.nobs == 230 and str(model.sample[0]) == "1969Q2"
        np.testing.assert_allclose(
            model.log_likelihood(parameters), reference.log_likelihood(parameters),
            rtol=0, atol=1e-10,
        )
    assert model.mean_terms.to_dict() == {
        "c": "Intercept",
        "rho_1": "Inflation[t-1]",
        "rho_2": "Inflation[t-2]",
        "phi_1": "SPF",
        "phi_2": "SPF[t-1]",
    }
    assert model.freq == "Quarterly"
    # hold_back expresses the same sample by count, as in statsmodels AutoReg.
    same = bg.BEGE(presample, endog="Inflation", exog="SPF", lags=2, exog_lags=1, hold_back=2)
    assert same.index.equals(model.index)


def test_exog_lag_design_and_dict_lags():
    index = pd.period_range("2000Q1", periods=10, freq="Q")
    frame = pd.DataFrame(
        {"y": np.linspace(0, 1, 10), "a": np.arange(10.0), "b": np.arange(10.0) ** 2},
        index=index,
    )
    model = bg.BEGE(frame, endog="y", exog=["a", "b"], lags=1, exog_lags={"a": [0, 2]})
    assert model.hold_back == 2 and model.nobs == 8
    design = model.design_matrix
    assert list(design.columns) == ["c", "rho_1", "phi_1", "phi_2", "phi_3"]
    np.testing.assert_allclose(design.phi_2, frame.a.shift(2).iloc[2:])
    np.testing.assert_allclose(design.phi_3, frame.b.iloc[2:])
    assert model.mean_terms["phi_2"] == "a[t-2]"


def test_missing_values_drop_only_at_the_ends():
    y = pd.Series([np.nan, 0.1, -0.2, 0.3, 0.2, np.nan],
                  index=pd.period_range("2000Q1", periods=6, freq="Q"), name="y")
    with pytest.raises(ValueError, match="missing values at 2000Q1"):
        bg.BEGE(y, volatility="constant")
    model = bg.BEGE(y, volatility="constant", missing="drop")
    assert model.nobs == 4 and str(model.sample[0]) == "2000Q2"
    inner = y.copy()
    inner.iloc[3] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        bg.BEGE(inner, volatility="constant", missing="drop")
    with pytest.raises(ValueError, match="lags need 1"):
        bg.BEGE(y.fillna(0), lags=1, start="2000Q1")


def test_specification_is_written_in_unicode_and_latex(presample):
    model = bg.BEGE(presample, endog="Inflation", exog="SPF", lags=1, volatility="egarch",
                    start="1969Q2")
    text = str(model.specification)
    assert "Inflationₜ = c + ρ₁ Inflationₜ₋₁ + φ₁ SPFₜ + uₜ" in text
    assert "ln pₜ = ωₚ" in text and "Kₜ = 3" in text
    latex = model.specification.as_latex()
    assert r"\rho_{1}" in latex and r"\mathrm{SPF}_{t}" in latex
    assert 'class="math' in model._repr_html_()
    for name in ("constant", "badgood", "inflationdeflation", "full"):
        assert "pₜ" in str(bg.BEGE([0.1, 0.2, -0.1], volatility=name).specification)


def test_random_starts_are_feasible_and_fits_are_reproducible():
    data = bg.BEGE(np.zeros(4), mean="zero", volatility="constant").simulate(
        [2.0, 1.0, 0.5, 0.6], 120, burn=20, seed=3
    ).data
    for volatility in ("constant", "badgood", "inflationdeflation", "full", "egarch"):
        model = bg.BEGE(data, volatility=volatility)
        draws = model.random_starts(25, seed=1)
        assert draws.shape == (25, model.num_params)
        bounds = np.asarray(model.bounds)
        assert np.all(draws >= bounds[:, 0]) and np.all(draws <= bounds[:, 1])
        assert all(np.isfinite(model.log_likelihood(a)) for a in draws)
    model = bg.BEGE(data, volatility="badgood")
    first = model.fit(seed=5, maxiter=20, n_starts=2, n_candidates=30, cov_type=None)
    again = model.fit(seed=5, maxiter=20, n_starts=2, n_candidates=30, cov_type=None)
    pd.testing.assert_series_equal(first.params, again.params)
    assert first.seed == 5 and len(first.starts) >= 2
    assert first.loglikelihood >= first.starts["initial loglik"].max() - 1e-8
    fresh = model.fit(maxiter=2, n_starts=1, n_candidates=5, cov_type=None)
    assert isinstance(fresh.seed, int)


def test_bounds_are_the_parameter_space_and_starts_are_random():
    rng = np.random.default_rng(7)
    frame = pd.DataFrame({"y": rng.normal(size=150), "x": rng.normal(size=150)})
    for volatility in ("constant", "badgood", "inflationdeflation", "full", "egarch"):
        model = bg.BEGE(frame, endog="y", exog="x", lags=1, volatility=volatility)
        bounds = dict(zip(model.parameter_names, model.bounds))
        assert bounds["c"] == (-np.inf, np.inf) and bounds["phi_1"] == (-np.inf, np.inf)
        assert bounds["rho_1"] == (-1.0, 1.0)
        assert bounds["sigma_p"] == bounds["sigma_n"] == (0.0, np.inf)
        for name, (lower, upper) in bounds.items():
            if name.startswith(("rho_p", "rho_n", "beta")):
                assert (lower, upper) == (0.0, 1.0)
            elif name.startswith(("omega", "gamma")):
                assert (lower, upper) == (-np.inf, np.inf)
            elif name not in ("c", "rho_1", "phi_1"):
                assert (lower, upper) == (0.0, np.inf)
    # The bounds do not depend on the units of the data.
    scaled = bg.BEGE(frame.assign(y=100 * frame.y), endog="y", exog="x", lags=1,
                     volatility="full")
    assert scaled.bounds == bg.BEGE(frame, endog="y", exog="x", lags=1,
                                    volatility="full").bounds
    model = bg.BEGE(frame.y, volatility="badgood")
    result = model.fit(seed=3, n_starts=3, n_candidates=30, maxiter=30, cov_type=None)
    assert all(label.startswith("random") for label in result.starts.start)
    with pytest.raises(ValueError, match="n_candidates"):
        model.fit(n_candidates=0)
    # Differential evolution searches a finite box around the random draws.
    de = model.fit(method="de", maxiter=3, n_candidates=30, seed=1, cov_type=None)
    assert np.isfinite(de.loglikelihood)


def test_partial_start_params_and_optimizer_choices():
    rng = np.random.default_rng(4)
    model = bg.BEGE(rng.normal(size=80), volatility="constant")
    start = {"sigma_p": 0.6, "sigma_n": 0.6}
    result = model.fit(start_params=start, maxiter=50, cov_type=None)
    assert list(result.starts.start) == ["supplied"]
    assert result.starts["initial loglik"].iloc[0] == pytest.approx(
        model.log_likelihood({**dict(zip(model.parameter_names, model.starting_values())),
                              **start})
    )
    for method in ("l-bfgs-b", "powell", "nelder-mead", "tnc"):
        fitted = model.fit(method=method, n_starts=1, n_candidates=10, seed=0, maxiter=60,
                           cov_type=None)
        assert np.isfinite(fitted.loglikelihood) and fitted.method
    with pytest.raises(ValueError, match="Unknown parameter"):
        model.fit(start_params={"not_a_parameter": 1.0})
    with pytest.raises(ValueError, match="method"):
        model.fit(method="newton")


def test_summary_reports_specification_statistics_and_moment_quantiles():
    template = bg.BEGE(np.zeros(4), volatility="badgood")
    truth = [0.1, 0.3, 0.2, 0.6, 0.5, 0.1, 0.2, 0.5, 0.4]
    data = template.simulate(truth, 200, burn=50, seed=9).data.rename("Returns")
    model = bg.BEGE(data, volatility="badgood")
    result = model.fit(seed=2, n_starts=2, n_candidates=40, maxiter=200)
    text = str(result.summary())
    order = [text.index(s) for s in (
        "Model specification", "Mean model", "Volatility model", "Estimation",
        "Conditional moments over the sample", "Notes:")]
    assert order == sorted(order)
    for item in ("Log likelihood", "AIC", "BIC", "HQIC", "Converged", "Random seed: ",
                 "Returnsₜ = c + uₜ", "Good shape pₜ", "Kurtosis Kₜ"):
        assert item.split(": ")[0] in text
    assert result.hqic == pytest.approx(
        2 * np.log(np.log(result.nobs)) * result.df_model - 2 * result.loglikelihood
    )
    table = result.moment_summary()
    assert list(table.columns) == ["Mean", "Min", "5%", "25%", "Median", "75%", "95%", "Max"]
    np.testing.assert_allclose(table.loc["Variance Vₜ", "Median"],
                               result.paths.variance.median())
    # Parameters are labeled by the symbols of the printed specification.
    for label in ("ρₚ", "φₙ", "σₚ", "Good-environment scale"):
        assert label in text
    assert "rho_p" not in text and "sigma_p" not in text
    assert r"\(\rho_{p}\)" in result.summary().as_html()
    html = result.summary().as_html()
    assert "<table" in html and 'class="math notranslate nohighlight"' in html
    if result.converged and result.covariance is not None:
        assert result.std_errors.notna().all()
    else:
        assert "Standard errors" in text


def test_new_plot_methods(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    result = inflation_model("egarch").fix(archived_parameters("egarch"))
    fig = result.plot_volatility(units="pp")
    np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), result.conditional_volatility)
    plt.close(fig)
    fig = result.plot_volatility("variance")
    np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), result.conditional_variance)
    plt.close(fig)
    fig = result.plot_shapes(separate=True)
    assert len(fig.axes) == 2
    np.testing.assert_allclose(fig.axes[1].lines[0].get_ydata(), result.conditional_n)
    fig.savefig(tmp_path / "shapes.png")
    plt.close(fig)


class GJRByStep(bg.ShapeProcess):
    """Full BEGE written with step() and initial(), filtered in Python."""

    name = "GJR by step"
    parameter_names = bg.FullBEGE.parameter_names

    def step(self, state, innovation, params):
        return bg.FullBEGE.step(bg.FullBEGE(), state, innovation, params)

    def initial(self, params):
        return bg.FullBEGE().initial(params)


def test_custom_shape_process_uses_step_and_generic_starts():
    model = inflation_model("full")
    custom = bg.BEGE(model.data, mean=bg.ARXMean(1), x=model.exog,
                     lagged=model.design[:, 1], volatility=GJRByStep())
    parameters = archived_parameters("full")
    np.testing.assert_allclose(custom.log_likelihood(parameters),
                               model.log_likelihood(parameters), rtol=1e-12)
    draws = custom.random_starts(5, seed=0)
    assert all(np.isfinite(custom.log_likelihood(a)) for a in draws)
    assert "GJR by step" in str(custom.specification)


class InMean(bg.BEGE):
    """BEGE-in-mean: the conditional variance enters the mean."""

    extra_parameters = {"lam": (-5.0, 5.0)}

    def conditional_inputs(self, params):
        mean, extra, vol = self.split_params(params)
        base = self.offset + self.design @ mean
        state = self.volatility.initial(vol)
        u, mu, shapes = np.empty(self.nobs), np.empty(self.nobs), np.empty((self.nobs, 2))
        for t in range(self.nobs):
            shapes[t] = state
            variance = state[0] * vol[-2] ** 2 + state[1] * vol[-1] ** 2
            mu[t] = base[t] + extra["lam"] * variance
            u[t] = self.y[t] - mu[t]
            state = self.volatility.step(state, u[t], vol)
        return u, mu, shapes[:, 0], shapes[:, 1]


def test_subclass_with_extra_parameters():
    data = bg.datasets.load_quarterly_inflation()
    base = bg.BEGE(data, endog="Inflation", exog="SPF", lags=1, volatility="full")
    model = InMean(data, endog="Inflation", exog="SPF", lags=1, volatility="full")
    assert model.parameter_names[3] == "lam"
    a = base.starting_values()
    np.testing.assert_allclose(
        model.log_likelihood(np.r_[a[:3], 0.0, a[3:]]), base.log_likelihood(a), rtol=1e-12
    )
    result = model.fit(seed=1, n_starts=1, n_candidates=10, maxiter=3, cov_type=None)
    assert [g[0] for g in result.parameter_groups()] == [
        "Mean model", "Additional parameters", "Volatility model"]
    assert "λ" in str(result.summary())  # printed by its symbol


def test_simulated_monthly_data_match_their_model():
    data = bg.datasets.load_simulated_monthly()
    assert data.shape == (1200, 2) and list(data.columns) == ["y", "x"]
    assert str(data.index[0]) == "1926-01" and data.index.freqstr.startswith("M")
    truth = bg.datasets.simulated_parameters()
    model = bg.BEGE(data, endog="y", exog="x", exog_lags=[1], lags=1, volatility="full")
    assert list(model.parameter_names) == list(truth)
    assert np.isfinite(model.log_likelihood(truth))
    symbols = model.parameter_symbols
    assert symbols["phi_n_minus"] == "φₙ⁻" and symbols["rho_1"] == "ρ₁"
    assert "ρ₁ (rho_1)" in str(model)
