"""Time-series alignment, AR dynamics and public plotting contracts."""

import numpy as np
import pandas as pd
import pytest
from bege_current import BEGE, ARXMean
from bege_current.datasets import (
    inflation_model,
    archived_parameters,
    load_quarterly_inflation,
)


def test_named_data_and_regressors_match_manual_arx():
    index = pd.period_range("2000Q1", periods=12, freq="Q")
    y = pd.Series(np.linspace(-0.5, 1.0, 12), index=index, name="Inflation")
    x = pd.DataFrame(
        {"SPF": np.arange(12) / 10, "Gap": np.cos(np.arange(12))}, index=index
    )
    model = BEGE(data=y, mean="ARX", lags=[1, 4], exog=x, volatility="constant")
    beta = [0.1, 0.2, 0.15, 0.3, -0.1]
    result = model.fix(beta + [2.0, 1.5, 0.5, 0.75])
    expected = 0.1 + 0.2 * y.shift(1) + 0.15 * y.shift(4) + 0.3 * x.SPF - 0.1 * x.Gap
    np.testing.assert_allclose(result.fittedvalues, expected.iloc[4:])
    np.testing.assert_allclose(result.resid, y.iloc[4:] - expected.iloc[4:])
    pd.testing.assert_series_equal(model.data, y)
    pd.testing.assert_series_equal(model.endog, y.iloc[4:])
    pd.testing.assert_frame_equal(model.exog, x.iloc[4:])
    assert model.nobs == 8 and model.hold_back == 4
    assert model.mean_terms.to_dict() == {
        "c": "Intercept",
        "rho_1": "Inflation[t-1]",
        "rho_4": "Inflation[t-4]",
        "phi_1": "SPF",
        "phi_2": "Gap",
    }
    assert model.design_matrix.index.equals(result.paths.index)
    # Caller changes and exposed data copies cannot invalidate fitted data.
    original_copy = model.data
    estimation_copy = model.endog
    predictors_copy = model.exog
    original_copy.iloc[0] = 99
    estimation_copy.iloc[0] = 99
    predictors_copy.iloc[0, 0] = 99
    y.iloc[:] = 99
    x.iloc[:, :] = 99
    pd.testing.assert_frame_equal(model.evaluate(result.params), result.paths)
    assert model.data.iloc[0] == -0.5
    assert "SPF" in str(result.summary())


def test_convenience_interface_preserves_inflation_likelihood():
    data = load_quarterly_inflation()
    model = BEGE(
        data=data[["Inflation"]],
        mean="ARX",
        lags=1,
        exog=data[["SPF"]],
        lagged=data["Inflation_lag_1"],
        volatility="full",
    )
    old = inflation_model("full")
    parameters = archived_parameters("full")
    pd.testing.assert_frame_equal(model.evaluate(parameters), old.evaluate(parameters))
    assert model.nobs == len(model.data) == 230
    assert model.mean_terms["phi_1"] == "SPF"


@pytest.mark.parametrize("lags", [4, [1, 4]])
def test_ar_simulation_uses_selected_lags_and_refilters(lags):
    model = BEGE(
        np.zeros(10),
        mean="ARX",
        lags=lags,
        exog=np.zeros((10, 2)),
        volatility="constant",
    )
    coefficients = (
        [0.2]
        + ([0.1] * 4 if lags == 4 else [0.2, 0.15])
        + [0.3, -0.2, 2, 1.5, 0.5, 0.75]
    )
    initial = [1.0, -0.5, 0.2, 0.4]
    exog = np.random.default_rng(7).normal(size=(20, 2))
    simulation = model.simulate(
        coefficients, nobs=20, burn=0, seed=11, exog=exog, initial_y=initial
    )
    history = np.r_[initial, simulation.data]
    selected = model.mean.lag_indices
    manual = np.array(
        [
            0.2
            + sum(
                coefficients[1 + j] * history[4 + t - lag]
                for j, lag in enumerate(selected)
            )
            + 0.3 * exog[t, 0]
            - 0.2 * exog[t, 1]
            for t in range(20)
        ]
    )
    np.testing.assert_allclose(simulation.paths["mean"], manual)
    precomputed = np.column_stack([history[4 - lag : 24 - lag] for lag in selected])
    refilter = BEGE(
        simulation.data,
        mean="ARX",
        lags=lags,
        exog=exog,
        lagged=precomputed,
        volatility="constant",
    ).evaluate(coefficients)
    np.testing.assert_allclose(
        refilter[["mean", "p", "n"]], simulation.paths[["mean", "p", "n"]]
    )


def test_general_ar_stationarity_matches_known_roots():
    roots = np.array([0.5, -0.4, 0.3, 0.1])
    coefficients = -np.poly(roots)[1:]
    mean = ARXMean(4, intercept=False)
    assert (mean.constraints(coefficients) > 0).all()
    assert (mean.constraints(-np.poly([1.01, -0.4, 0.3, 0.1])[1:]) < 0).any()
    sparse = ARXMean([4], intercept=False)
    assert (sparse.constraints([0.9]) > 0).all()
    assert (sparse.constraints([1.01]) < 0).any()


@pytest.mark.parametrize("lags", [-1, True, 1.5, [0], [1, 1], [1, 1.5]])
def test_bad_lags_rejected(lags):
    with pytest.raises(ValueError):
        BEGE(np.arange(12), mean="ARX", lags=lags)


@pytest.mark.parametrize(
    "options",
    [
        {"endog": [1, 2, 3]},
        {"y": [1, 2, 3]},
        {"exog": "SPF"},
        {"hold_back": 0, "lags": 1},
        {"missing": "ignore"},
        {"volatility": "garch-unknown"},
        {"x": [1, 2, 3], "exog": [1, 2, 3]},
        {"mean": ARXMean(1), "lags": 2},
        {"mean": "unknown"},
        {"mean": "AR", "exog": [1, 2, 3]},
        {"mean": "constant", "exog": [1, 2, 3]},
        {"mean": "zero", "lags": 1},
    ],
)
def test_ambiguous_options_rejected(options):
    with pytest.raises(ValueError):
        BEGE([1, 2, 3], **options)


def test_default_ar_and_exogenous_options():
    y = np.arange(12)
    assert BEGE(y, lags=4).mean.lag_indices == (1, 2, 3, 4)
    assert BEGE(y, exog=y).mean.lag_indices == ()
    assert BEGE(y, mean="AR").mean.lag_indices == (1,)
    assert BEGE(y, mean="ARX", lags=0, intercept=False).mean_names == []
    forecast = BEGE(y, mean="forecast", exog=y)
    assert forecast.mean_terms.empty
    with pytest.raises(ValueError, match="one forecast column"):
        BEGE(y, mean="forecast", exog=np.zeros((6, 2)))


def test_index_alignment_and_missing_observations():
    y = pd.Series([1.0, 2.0, 3.0], index=pd.period_range("2020Q1", periods=3, freq="Q"))
    for invalid in [y.iloc[::-1], y.iloc[[0, 0, 1]], y.iloc[[0, 2]]]:
        with pytest.raises(ValueError):
            BEGE(invalid, mean="ARX")
    with pytest.raises(ValueError, match="exactly match"):
        BEGE(y, exog=y.iloc[::-1])
    with pytest.raises(ValueError, match="missing values"):
        BEGE([1, np.nan, 2])
    with pytest.raises(ValueError, match="Not enough"):
        BEGE(y, lags=4)
    with pytest.raises(ValueError, match="one series"):
        BEGE(pd.DataFrame({"a": y, "b": y}))
    # A supplied forecast is copied, just like the observed series.
    forecast = np.array([0.1, 0.2, 0.3])
    model = BEGE(y, mean="forecast", exog=forecast)
    forecast[:] = 10
    np.testing.assert_allclose(model.offset, [0.1, 0.2, 0.3])


def test_small_arx_fit_uses_the_aligned_sample():
    rng = np.random.default_rng(22)
    y = pd.Series(
        rng.normal(size=50),
        index=pd.date_range("2000-01-01", periods=50, freq="D"),
        name="y",
    )
    model = BEGE(
        data=y,
        mean="ARX",
        lags=[1, 4],
        exog=y.shift(0).rename("x") * 0.1 + rng.normal(size=50),
        volatility="constant",
    )
    start = model.starting_values()
    result = model.fit(maxiter=2)
    assert result.loglikelihood >= model.log_likelihood(start) - 1e-8
    assert result.nobs == 46
    assert result.fittedvalues.index.equals(y.index[4:])


def test_path_plots_preserve_data_reference_lines_and_global_style(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model = inflation_model("full")
    result = model.fix(archived_parameters("full"))
    original = plt.rcParams.copy()
    fig = result.plot_moments(units="pp", start="2000Q1", end="2020Q4")
    assert len(fig.axes) == 3
    assert fig.axes[0].get_ylabel() == "(pp)²"
    for ax, column in zip(fig.axes, ["variance", "skewness", "kurtosis"]):
        np.testing.assert_allclose(
            ax.lines[0].get_ydata(), result.paths.loc["2000Q1":"2020Q4", column]
        )
    np.testing.assert_allclose(fig.axes[1].lines[1].get_ydata(), [0, 0])
    np.testing.assert_allclose(fig.axes[2].lines[1].get_ydata(), [3, 3])
    assert not fig.subfigs  # A plain figure: no status header.
    assert fig.axes[0].get_title(loc="left").startswith("Panel A: Conditional variance")
    assert fig.axes[0].title.get_fontname() != "DejaVu Sans"
    fig.savefig(tmp_path / "moments.svg")
    plt.close(fig)
    dashboard = result.plot()
    assert len(dashboard.axes) == 6
    assert len(dashboard.axes[2].lines) == 2  # Both shape paths in one panel.
    plt.close(dashboard)
    fitted = result.plot_fit()
    np.testing.assert_allclose(fitted.axes[0].lines[1].get_ydata(), result.fittedvalues)
    plt.close(fitted)
    for key in ("font.size", "axes.facecolor", "axes.edgecolor", "figure.facecolor"):
        assert original[key] == plt.rcParams[key]
    with pytest.raises(ValueError, match="columns"):
        result.plot(["not_a_path"])
    with pytest.raises(ValueError, match="no observations"):
        result.plot(start="2100Q1")
    # Numeric indices and single selected paths also render.
    simple = BEGE([0.1, -0.2, 0.3], volatility="constant").fix([0, 2, 1.5, 0.5, 0.75])
    fig = simple.plot("variance")
    assert len(fig.axes) == 1
    fig.savefig(tmp_path / "numeric.png")
    plt.close(fig)


def test_journal_style_recession_shading_and_nber_dates():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import bege_current.api as bg

    recessions = bg.datasets.nber_recessions()
    assert list(recessions.columns) == ["peak", "trough"]
    assert (recessions.trough > recessions.peak).all()
    assert str(recessions.peak.iloc[-1]) == "2020-02"
    quarterly = bg.datasets.nber_recessions("Q")
    assert str(quarterly.peak.iloc[-1]) == "2020Q1"

    rc = bg.journal_rc()
    assert rc["axes.spines.top"] is False and rc["axes.grid"] is False
    original = plt.rcParams["font.size"]
    with bg.journal_style():
        assert plt.rcParams["font.size"] == rc["font.size"]
    assert plt.rcParams["font.size"] == original

    result = inflation_model("full").fix(archived_parameters("full"))
    fig = result.plot_moments(shade=recessions, start="2000Q1")
    spans = [p for p in fig.axes[0].patches if p.get_zorder() == 0]
    assert len(spans) == 3  # 2001, 2007-09 and 2020 recessions after 2000.
    plt.close(fig)
    fig = result.plot(["variance"], shade=[("2008Q1", "2009Q2")], panel_labels=False)
    assert fig.axes[0].get_title(loc="left") == "Conditional variance $V_t$"
    plt.close(fig)
