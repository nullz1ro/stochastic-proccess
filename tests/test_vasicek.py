from dataclasses import replace
from datetime import date

import numpy as np
import pytest
from scipy.special import ndtr

from range_accrual.model import CIR, Model, Vasicek, simulate, vasicek_bond, cir_bond
from range_accrual.pricing import Product, price_range_accrual


START = date(2021, 12, 10)
END = date(2022, 12, 10)


def test_vasicek_moments_and_negative_rates():
    rate = Vasicek(.00125, .7, .0025, .003)
    paths = simulate(Model(usd=rate), END, 30_000, seed=7)
    values = paths.usd[:, -1]
    mean = rate.theta+(rate.initial-rate.theta)*np.exp(-rate.kappa)
    variance = rate.sigma**2*(-np.expm1(-2*rate.kappa))/(2*rate.kappa)
    assert abs(values.mean()-mean) < 4*np.sqrt(variance/len(values))
    assert abs(values.var()-variance) < 4*variance*np.sqrt(2/(len(values)-1))
    probability = ndtr(-mean/np.sqrt(variance))
    assert abs((values < 0).mean()-probability) < 4*np.sqrt(probability*(1-probability)/len(values))


def test_unbounded_vasicek_matches_bond():
    base = Model()
    model = replace(base, rub=Vasicek.from_cir(base.rub), usd=Vasicek.from_cir(base.usd))
    product = Product(None, None, 1, START, END)
    result = price_range_accrual(product, model, n_paths=20_000)
    assert abs(result.price-vasicek_bond(model.rub, 1)) < 4*result.standard_error+2e-5


def test_vasicek_constant_negative_rates():
    rate = Vasicek(-.01, 1, -.01, 0)
    model = Model(rub=rate, usd=rate, fx_vol=0)
    paths = simulate(model, END, 3)
    np.testing.assert_allclose(paths.rub, -.01)
    np.testing.assert_allclose(paths.fx, model.spot)
    np.testing.assert_allclose(paths.discount[:, -1], np.exp(.01))
    assert vasicek_bond(rate, 1) == pytest.approx(np.exp(.01))
    positive = Vasicek(.05, 1, .03, 0)
    assert vasicek_bond(positive, 1) == pytest.approx(cir_bond(CIR(.05, 1, .03, 0), 1))


def test_vasicek_parameters():
    cir = CIR(.075, 1, .075, .08)
    alternative = Vasicek.from_cir(cir)
    assert alternative.sigma**2 == pytest.approx(cir.sigma**2*cir.initial)
    for args in [(0, 0, 0, .1), (0, 1, 0, -.1), (np.nan, 1, 0, .1)]:
        with pytest.raises(ValueError):
            Vasicek(*args)
