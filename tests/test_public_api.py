"""Independent identities and packaging contracts for the public interface."""
import importlib.metadata
import numpy as np
import pytest
import bege_current as bege

def test_version_matches_distribution():
    assert bege.__version__ == importlib.metadata.version("bege-current")

def test_closed_form_example():
    np.testing.assert_allclose(bege.bege_logpdf(-.25,2,1,.5,.25), np.log(16/(9*np.e)),rtol=0,atol=1e-12)

def test_laplace_special_case():
    u=np.array([-2.,-.1,0.,.3,2.])
    np.testing.assert_allclose(bege.bege_logpdf(u,1,1,.7,.7),-np.log(1.4)-abs(u)/.7,rtol=0,atol=1e-11)

def test_reflection_and_change_of_units():
    u=np.array([-.4,.1,1.3])
    expected=bege.bege_logpdf(u,2.3,1.4,.6,.9)
    np.testing.assert_allclose(bege.bege_logpdf(-u,1.4,2.3,.9,.6),expected,atol=1e-11)
    np.testing.assert_allclose(bege.bege_logpdf(100*u,2.3,1.4,60.,90.),expected-np.log(100),atol=1e-11)

@pytest.mark.parametrize("axis",range(5))
def test_log_density_derivative(axis):
    args=np.array([.2,2.3,1.4,.6,.9])
    _,partials=bege.bege_logpdf_with_partials(*args)
    h=1e-5
    plus=args.copy()
    minus=args.copy()
    plus[axis]+=h
    minus[axis]-=h
    finite=(bege.bege_logpdf(*plus)-bege.bege_logpdf(*minus))/(2*h)
    np.testing.assert_allclose(partials[...,axis],finite,rtol=2e-5,atol=2e-6)

def test_model_score_and_invalid_input():
    data=np.array([-.4,.1,.6,-.2,.9,.3])
    params=bege.default_initial_guess(data)
    model=bege.BEGEModel()
    result=model.log_likelihood_and_score(data,params)
    assert result.observation_scores.shape==(6,11)
    for axis in range(11):
        h=1e-6
        plus=params.copy()
        minus=params.copy()
        plus[axis]+=h
        minus[axis]-=h
        finite=(model.log_likelihood(data,plus)-model.log_likelihood(data,minus))/(2*h)
        np.testing.assert_allclose(result.gradient[axis],finite,rtol=2e-4,atol=1e-5)
    with pytest.raises(ValueError):
        bege.default_initial_guess(np.array([np.nan]))
