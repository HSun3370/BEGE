"""Public import paths, functional density API and saved-object compatibility."""

import importlib
import inspect
import pickle
import subprocess
import sys

import bege_current.api as bg
import numpy as np
import pandas as pd
import pytest


@pytest.mark.parametrize(
    "module",
    [
        "bege_current.api",
        "bege_current.tsa.api",
        "bege_current.distributions.api",
        "bege_current.graphics.api",
        "bege_current.legacy.api",
    ],
)
def test_all_exports_exist_and_are_unique(module):
    api = importlib.import_module(module)
    assert len(api.__all__) == len(set(api.__all__))
    for name in api.__all__:
        assert getattr(api, name) is not None


@pytest.mark.parametrize(
    "old_path,new_path,names",
    [
        ("bege_current.estimation.base", "bege_current.tsa.bege", ["BEGE"]),
        (
            "bege_current.estimation.mean",
            "bege_current.tsa.mean",
            ["ARXMean", "ZeroMean"],
        ),
        (
            "bege_current.estimation.volatility",
            "bege_current.tsa.volatility",
            ["FullBEGE", "BEGEEGARCH"],
        ),
        (
            "bege_current.estimation.optimizers",
            "bege_current.base.optimizer",
            ["MaximumLikelihood"],
        ),
        (
            "bege_current.estimation.distribution",
            "bege_current.distributions.bege",
            ["BEGEDistribution"],
        ),
        (
            "bege_current.evaluation.results",
            "bege_current.tsa.results",
            ["BEGEResult", "SimulationResult"],
        ),
        (
            "bege_current.evaluation.plots",
            "bege_current.graphics.tsaplots",
            ["plot_paths"],
        ),
        (
            "bege_current.model",
            "bege_current.legacy.model",
            ["BEGEModel", "filter_states"],
        ),
        (
            "bege_current._legacy_estimation",
            "bege_current.legacy.estimation",
            ["BEGEFit", "estimate_bege"],
        ),
        (
            "bege_current.density",
            "bege_current.distributions.bege",
            ["bege_logpdf", "bege_logpdf_with_partials"],
        ),
    ],
)
def test_old_paths_reexport_one_implementation(old_path, new_path, names):
    old, new = importlib.import_module(old_path), importlib.import_module(new_path)
    for name in names:
        assert getattr(old, name) is getattr(new, name)


def test_api_model_fit_and_density_are_separate():
    assert inspect.isclass(bg.BEGE)
    assert bg.BEGE.__module__ == "bege_current.tsa.bege"
    assert bg.BEGE is bg.tsa.BEGE
    assert inspect.isfunction(bg.bege_pdf)
    assert bg.bege_pdf is bg.distributions.bege_pdf
    data = bg.datasets.load_quarterly_inflation()
    model = bg.BEGE(
        data=data.Inflation,
        mean="ARX",
        lags=1,
        exog=data[["SPF"]],
        volatility="constant",
    )
    result = model.fit(maxiter=2)
    assert isinstance(result, bg.BEGEResult)
    assert result.nobs == 229
    np.testing.assert_allclose(result.fittedvalues + result.resid, model.endog)
    assert "SPF" in str(result.summary())


def test_functional_density_moments_and_seeded_sampling():
    # Difference of two equally scaled exponential shocks is Laplace.
    points = np.array([-2.0, -0.1, 0.0, 0.5, 2.0])
    np.testing.assert_allclose(
        bg.bege_pdf(points, 1, 1, 0.5, 0.5), np.exp(-2 * abs(points)), rtol=1e-12
    )
    moments = bg.bege_moments(1, 1, 0.5, 0.5)
    assert moments["variance"] == 0.5
    assert moments["skewness"] == 0
    assert moments["kurtosis"] == 6
    draws = bg.bege_rvs(2, 1.5, 0.5, 0.75, size=100, random_state=1234)
    rng = np.random.default_rng(1234)
    expected = 0.5 * (rng.gamma(2, size=100) - 2) - 0.75 * (
        rng.gamma(1.5, size=100) - 1.5
    )
    np.testing.assert_array_equal(draws, expected)
    adapter = bg.BEGEDistribution()
    np.testing.assert_array_equal(
        draws,
        adapter.simulate(2, 1.5, 0.5, 0.75, np.random.default_rng(1234), size=100),
    )
    np.testing.assert_array_equal(
        adapter.pdf(points, 2, 1.5, 0.5, 0.75), bg.bege_pdf(points, 2, 1.5, 0.5, 0.75)
    )
    with pytest.raises(ValueError, match="positive"):
        bg.bege_rvs(-1, 2, 0.5, 0.5, size=10)


def test_previous_saved_class_paths_still_load(monkeypatch):
    result = bg.BEGE([0.1, -0.3, 0.5], volatility="constant").fix(
        [0, 2, 1.5, 0.5, 0.75]
    )
    with monkeypatch.context() as patch:
        patch.setattr(bg.BEGE, "__module__", "bege_current.estimation.base")
        patch.setattr(bg.BEGEResult, "__module__", "bege_current.evaluation.results")
        patch.setattr(bg.ConstantMean, "__module__", "bege_current.estimation.mean")
        patch.setattr(
            bg.ConstantBEGE, "__module__", "bege_current.estimation.volatility"
        )
        patch.setattr(
            bg.BEGEDistribution, "__module__", "bege_current.estimation.distribution"
        )
        saved = pickle.dumps(result)
    restored = pickle.loads(saved)
    assert type(restored.model) is bg.BEGE
    pd.testing.assert_frame_equal(
        restored.model.evaluate(restored.params), result.paths
    )


def test_direct_imports_are_lightweight_and_new_api_avoids_legacy_modules():
    snippets = [
        "import bege_current; assert 'numpy' not in sys.modules; assert 'pandas' not in sys.modules",
        "from bege_current.distributions.bege import bege_pdf; assert 'pandas' not in sys.modules; assert 'matplotlib' not in sys.modules",
        "import bege_current.api; assert 'matplotlib.pyplot' not in sys.modules; assert not any(m.startswith(('bege_current.estimation', 'bege_current.evaluation', 'bege_current.legacy')) for m in sys.modules)",
    ]
    for snippet in snippets:
        subprocess.run(
            [sys.executable, "-c", "import sys; " + snippet],
            check=True,
            capture_output=True,
            text=True,
        )
