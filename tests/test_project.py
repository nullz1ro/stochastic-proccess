from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest
from scipy.special import ndtr

from range_accrual.model import CIR, Model, simulate, cir_bond
from range_accrual.analytics import constant_rate_price
from range_accrual.pricing import Product, price_range_accrual, discounted_payoffs

START = date(2021, 12, 10)
END = date(2022, 12, 10)


def test_constant_rates_and_fx_formula():
    model = Model(rub=CIR(.05, 1, .05, 0), usd=CIR(.02, 1, .02, 0), fx_vol=0)
    paths = simulate(model, END, 3)
    t = np.arange(366) / 365
    np.testing.assert_allclose(paths.fx, np.broadcast_to(model.spot*np.exp(.03*t), (3, 366)))
    np.testing.assert_allclose(paths.discount, np.broadcast_to(np.exp(-.05*t), (3, 366)))
    result = price_range_accrual([None, None, 1000, START, END], model, n_paths=3)
    assert result.price == pytest.approx(1000*np.exp(-.05))


def test_boundaries_and_daily_convention():
    model = Model(rub=CIR(0, 1, 0, 0), usd=CIR(0, 1, 0, 0), fx_vol=0, spot=1)
    paths = simulate(model, START + timedelta(days=2), 3)
    product = Product(1, 1, 100, START, paths.dates[-1])
    np.testing.assert_array_equal(discounted_payoffs(product, paths), 100)
    paths.fx[:, 0] = 99  # Начальная дата не участвует в начислении.
    paths.fx[:, 1] = 2
    np.testing.assert_array_equal(discounted_payoffs(product, paths), 50)
    assert price_range_accrual(replace(product, upper=0, lower=None), model, n_paths=3).price == 0


def test_unbounded_matches_cir_bond():
    model = Model()
    result = price_range_accrual([None, None, 1, START, END], model, n_paths=20_000)
    assert abs(result.price - cir_bond(model.rub, 1)) < 4*result.standard_error + 2e-5


def test_constant_rates_range_has_analytic_expectation():
    model = Model(rub=CIR(.05, 1, .05, 0), usd=CIR(.02, 1, .02, 0))
    t = np.arange(1, 366)/365
    mean = np.log(model.spot) + (.03 - model.fx_vol**2/2)*t
    sd = model.fx_vol*np.sqrt(t)
    exact = np.exp(-.05)*np.mean(ndtr((np.log(80)-mean)/sd)-ndtr((np.log(70)-mean)/sd))
    assert constant_rate_price(Product(80, 70, 1, START, END), model.spot, .05, .02, model.fx_vol) == pytest.approx(exact)
    result = price_range_accrual([80, 70, 1, START, END], model, n_paths=20_000)
    assert abs(result.price-exact) < 4*result.standard_error


def test_cir_mean_and_correlation():
    model = Model()
    paths = simulate(model, START + timedelta(days=1), 60_000)
    dt = 1/365
    z = []
    for rate, values in ((model.rub, paths.rub), (model.usd, paths.usd)):
        z.append((values[:, 1]-rate.initial-rate.kappa*(rate.theta-rate.initial)*dt)
                 / (rate.sigma*np.sqrt(rate.initial*dt)))
    z.append((np.log(paths.fx[:, 1]/model.spot)
              -(model.rub.initial-model.usd.initial-model.fx_vol**2/2)*dt) / (model.fx_vol*np.sqrt(dt)))
    np.testing.assert_allclose(np.corrcoef(z), model.correlation, atol=.015)
    paths = simulate(model, END, 10_000)
    for rate, values in ((model.rub, paths.rub), (model.usd, paths.usd)):
        expected = rate.theta+(rate.initial-rate.theta)*np.exp(-rate.kappa)
        assert abs(values[:, -1].mean()-expected) < 4*values[:, -1].std()/100
        assert np.all(values >= 0)
    assert np.all(paths.fx > 0)


def test_reproducibility_and_monotonicity():
    product = Product(80, 70, 100, START, START+timedelta(days=10))
    a = price_range_accrual(product, n_paths=100, seed=7)
    assert a == price_range_accrual(product, n_paths=100, seed=7)
    b = price_range_accrual(replace(product, lower=60, upper=90), n_paths=100, seed=7)
    assert b.price >= a.price
    assert price_range_accrual(replace(product, notional=200), n_paths=100, seed=7).price == 2*a.price
    assert price_range_accrual(replace(product, notional=0), n_paths=100).price == 0
    low = price_range_accrual(replace(product, upper=None), n_paths=100, seed=7)
    high = price_range_accrual(replace(product, lower=None), n_paths=100, seed=7)
    assert low.price >= a.price and high.price >= a.price


@pytest.mark.parametrize('kwargs', [{'spot': 0}, {'fx_vol': -1}, {'fx_vol': np.nan},
    {'correlation': ((1, 2, 0), (2, 1, 0), (0, 0, 1))}])
def test_invalid_model(kwargs):
    with pytest.raises(ValueError):
        Model(**kwargs)


def test_invalid_inputs():
    for args in [(70, 80, 1, START, END), (80, 70, -1, START, END),
                 (None, None, 1, END, START), (np.inf, None, 1, START, END)]:
        with pytest.raises(ValueError):
            Product(*args)
    with pytest.raises(ValueError):
        price_range_accrual([None, None, 1, date(2022, 1, 1), END])
    for kwargs in ({'n_paths': 1}, {'n_paths': 2.5}, {'steps_per_day': 0}, {'batch_size': 0}):
        with pytest.raises(ValueError):
            price_range_accrual([None, None, 1, START, END], **kwargs)
    with pytest.raises(ValueError):
        simulate(Model(), END, 3, steps_per_day=3, coupling_steps=8)


def test_discounted_foreign_account_is_martingale():
    model = Model()
    paths = simulate(model, END, 20_000, seed=20211210)
    foreign_account = np.exp(paths.usd[:, :-1].sum(axis=1)/365)
    value = paths.discount[:, -1] * paths.fx[:, -1] * foreign_account
    error = value.std(ddof=1)/np.sqrt(len(value))
    assert abs(value.mean()-model.spot) < 4*error


def test_coupled_steps_use_same_brownian_path():
    model = Model(rub=CIR(.05, 1, .05, 0), usd=CIR(.02, 1, .02, 0))
    end = START + timedelta(days=10)
    daily = simulate(model, end, 100, steps_per_day=1, coupling_steps=8)
    fine = simulate(model, end, 100, steps_per_day=8, coupling_steps=8)
    np.testing.assert_allclose(daily.fx, fine.fx, rtol=1e-12)
    np.testing.assert_allclose(daily.discount, fine.discount, rtol=1e-12)


def test_analytic_price_bounds_and_zero_volatility():
    from range_accrual.analytics import constant_rate_price
    product = Product(None, None, 100, START, END)
    assert constant_rate_price(product, 1, .05, .02, .12) == pytest.approx(100*np.exp(-.05))
    assert constant_rate_price(replace(product, lower=1, upper=1), 1, 0, 0, 0) == 100
    assert constant_rate_price(replace(product, upper=0), 1, 0, 0, .12) == 0
    assert constant_rate_price(replace(product, lower=0), 1, 0, 0, .12) == 100
    two_sided = constant_rate_price(replace(product, lower=.9, upper=1.1), 1, 0, 0, .12)
    low = constant_rate_price(replace(product, lower=.9), 1, 0, 0, .12)
    high = constant_rate_price(replace(product, upper=1.1), 1, 0, 0, .12)
    assert two_sided == pytest.approx(low+high-100)


def test_volatility_uses_unequal_intervals():
    from range_accrual.calibration import estimate_fx_volatility
    dates = [START, START+timedelta(days=1), START+timedelta(days=4)]
    # Приращения 0.1 и -0.1 дают нулевой оцененный дрейф.
    rates = np.exp([0, .1, 0])
    expected = np.sqrt(.1**2*365 + .1**2*365/3)
    assert estimate_fx_volatility(dates, rates) == pytest.approx(expected)
    dt = np.array([0, 1, 4])/365
    assert estimate_fx_volatility(dates, np.exp(.05*dt)) < 1e-12
    with pytest.raises(ValueError):
        estimate_fx_volatility(dates[::-1], rates)


def test_historical_data_cutoff():
    from range_accrual.calibration import load_cbr_rates
    cutoff = date(2021, 11, 1)
    dates, rates = load_cbr_rates('data/usd_rub_20201210_20211210.xml', cutoff)
    assert max(dates) <= cutoff and len(dates) > 200
    dates, rates = load_cbr_rates('data/usd_rub_20201210_20211210.xml', START)
    assert dates[-1] == START and rates[-1] == 73.5998
