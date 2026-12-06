"""Сравнение CIR и Васичека: python compare_models.py."""
from dataclasses import asdict, replace
from datetime import date

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr

from experiments import OUTPUT, save_table
from range_accrual.model import Model, Vasicek, simulate, vasicek_bond
from range_accrual.pricing import Product, price_range_accrual, summarize


def main():
    OUTPUT.mkdir(exist_ok=True)
    cir = Model()
    vasicek = replace(cir, rub=Vasicek.from_cir(cir.rub), usd=Vasicek.from_cir(cir.usd))
    product = Product(80, 70, 1_000_000, cir.valuation_date, date(2022, 12, 10))
    rows = []
    samples = {}
    for name, model in [('CIR', cir), ('Vasicek', vasicek)]:
        estimate, values = price_range_accrual(product, model, return_samples=True)
        samples[name] = values
        delta = summarize(values-samples['CIR'])
        rows.append(dict(model=name, **asdict(estimate), difference=delta.price,
                         difference_se=delta.standard_error))
        print('модель:', name, 'цена:', estimate.price, flush=True)
    save_table('model_comparison.csv', rows)

    refined = {}
    for steps in (1, 2, 4, 8):
        estimate, values = price_range_accrual(product, vasicek, n_paths=20_000,
            steps_per_day=steps, coupling_steps=8, return_samples=True)
        refined[steps] = values
    rows = []
    for steps, values in refined.items():
        delta = summarize(values-refined[8])
        rows.append(dict(steps_per_day=steps, **asdict(summarize(values)),
                         difference_to_8=delta.price, difference_se=delta.standard_error))
    save_table('vasicek_time_step.csv', rows)

    rows = []
    terminal = {}
    for name, model in [('CIR', cir), ('Vasicek', vasicek)]:
        paths = simulate(model, product.end, n_paths=20_000, seed=123)
        terminal[name] = (paths.rub[:, -1].copy(), paths.usd[:, -1].copy())
        for currency, rate, values in [('RUB', model.rub, paths.rub), ('USD', model.usd, paths.usd)]:
            theoretical_mean = rate.theta+(rate.initial-rate.theta)*np.exp(-rate.kappa)
            if name == 'Vasicek':
                variance = rate.sigma**2*(-np.expm1(-2*rate.kappa))/(2*rate.kappa)
                negative_probability = ndtr(-theoretical_mean/np.sqrt(variance))
            else:
                negative_probability = 0.
            rows.append(dict(model=name, currency=currency, terminal_mean_pct=100*values[:, -1].mean(),
                theoretical_mean_pct=100*theoretical_mean, terminal_std_pct=100*values[:, -1].std(ddof=1),
                negative_terminal_pct=100*(values[:, -1] < 0).mean(),
                theoretical_negative_pct=100*negative_probability,
                negative_any_day_pct=100*(values[:, 1:] < 0).any(axis=1).mean()))
    save_table('rate_comparison.csv', rows)

    unbounded = replace(product, lower=None, upper=None)
    estimate = price_range_accrual(unbounded, vasicek, n_paths=20_000)
    exact = product.notional*vasicek_bond(vasicek.rub, 1)
    save_table('vasicek_bond_check.csv', [dict(**asdict(estimate), analytic=exact,
                                            error_in_se=(estimate.price-exact)/estimate.standard_error)])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for i, currency in enumerate(('RUB', 'USD')):
        bins = np.histogram_bin_edges(np.concatenate([v[i]*100 for v in terminal.values()]), bins=60)
        for name, values in terminal.items():
            axes[i].hist(values[i]*100, bins=bins, density=True, histtype='step', label='CIR' if name == 'CIR' else 'васичек')
        axes[i].set_xlabel(f'ставка {currency} через год, %')
        axes[i].set_ylabel('плотность')
        axes[i].grid(alpha=.2)
        axes[i].legend()
    axes[1].axvline(0, color='gray', linestyle='--')
    fig.tight_layout()
    fig.savefig(OUTPUT / 'rate_comparison.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    main()
