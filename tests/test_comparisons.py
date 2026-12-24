"""Comparison tables, tests and figures for several results."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

import bege_current as top
import bege_current.api as bg
from bege_current.datasets import archived_parameters, inflation_model

NAMES = ["full", "badgood", "inflationdeflation", "constant", "egarch"]


@pytest.fixture(scope="module")
def results():
    return {
        name: inflation_model(name).fix(archived_parameters(name, "ARX(1,1)"))
        for name in NAMES
    }


def test_new_functions_are_exported():
    for name in (
        "compare_estimates",
        "compare_moments",
        "describe",
        "ljung_box",
        "plot_comparison",
        "plot_series",
        "EstimatesTable",
    ):
        assert getattr(bg, name) is getattr(top, name)
        assert name in bg.__all__


def test_compare_estimates_groups_and_numbers(results):
    table = bg.compare_estimates(results, title="Five models")
    assert list(table.estimates.columns) == NAMES
    titles = [title for title, _ in table.groups]
    assert titles == ["Mean", "Good shape pₜ", "Bad shape nₜ", "Scales"]
    good = dict(table.groups)["Good shape pₜ"]
    # level, intercept, persistence, loadings (none, +, -), then EGARCH terms
    assert good[:6] == ["p_bar", "p0", "rho_p", "phi_p", "phi_p_plus", "phi_p_minus"]
    assert good[-4:] == ["omega_p", "beta_p", "alpha_p", "gamma_p"]
    assert table.estimates.loc["phi_p_minus", "full"] == pytest.approx(
        results["full"].params["phi_p_minus"]
    )
    assert np.isnan(table.estimates.loc["phi_p_minus", "badgood"])
    assert table.statistics.loc["Parameters", "constant"] == 7
    assert table.statistics.loc["Log likelihood", "egarch"] == pytest.approx(
        results["egarch"].llf
    )
    # Fixed results have no standard errors: dashes and a note.
    text = str(table)
    assert "(—)" in text and "withheld" in text and "Five models" in text
    html = table._repr_html_()
    assert "<strong>" in html and "\\(p_t\\)" in html and "\u2212" in html
    latex = table.as_latex()
    assert latex.startswith("\\begin{tabular}") and "\\toprule" in latex
    assert "$p_t$" in latex and "\\textbf{" in latex and "ₜ" not in latex


def test_compare_estimates_rejects_different_samples(results):
    other = bg.BEGE(
        bg.datasets.load_quarterly_inflation(presample=True),
        endog="Inflation",
        exog="SPF",
        lags=1,
        start="1980Q1",
        volatility="constant",
    )
    shorter = other.fix(archived_parameters("constant", "ARX(1,1)"))
    with pytest.raises(ValueError, match="identical observations"):
        bg.compare_estimates({"full": results["full"], "short": shorter})


def test_compare_moments(results):
    table = bg.compare_moments(results)
    assert list(table.columns) == NAMES
    assert ("Variance Vₜ", "Median") in table.index
    assert table.loc[("Kurtosis Kₜ", "Mean"), "full"] == pytest.approx(
        results["full"].paths["kurtosis"].mean()
    )
    constant = table.loc["Skewness Sₜ", "constant"]
    assert constant.max() - constant.min() < 1e-12
    with pytest.raises(ValueError, match="Not columns"):
        bg.compare_moments(results, columns="nonsense")


def test_describe_and_ljung_box():
    rng = np.random.default_rng(3)
    x = pd.Series(rng.standard_normal(500), name="x")
    table = bg.describe({"x": x, "AR": x.cumsum()})
    assert list(table.columns) == [
        "Obs.",
        "Mean",
        "Std. dev.",
        "Skewness",
        "Kurtosis",
        "AC(1)",
        "AC(1) of squares",
    ]
    assert table.loc["x", "Kurtosis"] == pytest.approx(x.kurt() + 3)
    assert table.loc["AR", "AC(1)"] > 0.9
    tests = bg.ljung_box(pd.DataFrame({"x": x, "AR": x.cumsum()}), lags=10)
    assert list(tests.columns) == ["Q(10)", "df", "p-value"]
    assert tests.loc["x", "p-value"] > 0.01 and tests.loc["AR", "p-value"] < 1e-10
    with pytest.raises(ValueError, match="lags"):
        bg.ljung_box(x, lags=0)


def test_lr_test_and_serial_correlation(results):
    lr, p, df = results["full"].compare_lr_test(results["badgood"])
    assert df == 2
    assert lr == pytest.approx(2 * (results["full"].llf - results["badgood"].llf))
    assert 0 < p < 1
    with pytest.raises(ValueError, match="local maximum"):
        results["badgood"].compare_lr_test(results["egarch"], df=1)
    with pytest.raises(ValueError, match="fewer parameters"):
        results["full"].compare_lr_test(results["egarch"])
    tests = results["full"].test_serial_correlation(lags=8)
    assert list(tests.index) == ["zₜ", "zₜ²"] and "Q(8)" in tests


def test_comparison_and_series_figures(results):
    shade = bg.datasets.nber_recessions()
    fig = bg.plot_comparison(results, units="pp", shade=shade)
    axes = fig.axes
    assert len(axes) == 3
    assert axes[0].get_title(loc="left").startswith("Panel A: Conditional variance")
    assert len(axes[0].get_lines()) == len(NAMES)
    assert [t.get_text() for t in fig.legends[0].get_texts()] == NAMES
    assert axes[0].get_lines()[0].get_linewidth() > axes[0].get_lines()[1].get_linewidth()
    data = bg.datasets.load_quarterly_inflation(presample=True)
    fig = bg.plot_series(
        data[["Inflation", "SPF"]],
        labels={"Inflation": "CPI inflation"},
        units="pp",
        shade=shade,
        start="1969Q2",
    )
    texts = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert texts == ["CPI inflation", "SPF"]
    with pytest.raises(ValueError, match="columns"):
        bg.plot_comparison(results, columns="nonsense")
    matplotlib.pyplot.close("all")
