"""Численные эксперименты. Запуск: python experiments.py."""
from dataclasses import asdict, replace
from datetime import date
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from range_accrual.model import CIR, Model, simulate, cir_bond
from range_accrual.calibration import load_cbr_rates, estimate_fx_volatility
from range_accrual.analytics import constant_rate_price
from range_accrual.pricing import Product, price_range_accrual, summarize


OUTPUT = Path('results')


def save_table(name, rows):
    with (OUTPUT / name).open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUTPUT.mkdir(exist_ok=True)
    model = Model()
    product = Product(80, 70, 1_000_000, model.valuation_date, date(2022, 12, 10))
    result, samples = price_range_accrual(product, model, return_samples=True)
    print('Основной расчет:', result, flush=True)
    (OUTPUT / 'price.json').write_text(json.dumps(asdict(result), indent=2)+'\n')
    save_table('sample_size.csv', [asdict(summarize(samples[:n])) for n in (1000, 5000, 20_000, 50_000, 100_000)])

    # Общие приращения броуновского движения позволяют оценить именно разность цен.
    refinements = {}
    for steps in (1, 2, 4, 8):
        estimate, values = price_range_accrual(product, model, n_paths=20_000,
            steps_per_day=steps, coupling_steps=8, return_samples=True)
        refinements[steps] = values
        print('Шагов в день:', steps, estimate.price, flush=True)
    rows = []
    for steps, values in refinements.items():
        delta = summarize(values-refinements[8])
        rows.append(dict(steps_per_day=steps, **asdict(summarize(values)),
                         difference_to_8=delta.price, difference_se=delta.standard_error))
    save_table('time_step.csv', rows)

    cases = [('base', model, product),
             ('vol_8pct', replace(model, fx_vol=.08), product),
             ('vol_16pct', replace(model, fx_vol=.16), product),
             ('independent', replace(model, correlation=tuple(map(tuple, np.eye(3)))), product),
             ('rub_theta_6pct', replace(model, rub=replace(model.rub, theta=.06)), product),
             ('rub_theta_9pct', replace(model, rub=replace(model.rub, theta=.09)), product),
             ('rub_kappa_half', replace(model, rub=replace(model.rub, kappa=.5)), product),
             ('rub_sigma_12pct', replace(model, rub=replace(model.rub, sigma=.12)), product),
             ('usd_theta_1pct', replace(model, usd=replace(model.usd, theta=.01)), product),
             ('usd_kappa_half', replace(model, usd=replace(model.usd, kappa=.35)), product),
             ('usd_sigma_5pct', replace(model, usd=replace(model.usd, sigma=.05)), product),
             ('no_upper', model, replace(product, upper=None)),
             ('no_lower', model, replace(product, lower=None)),
             ('unbounded', model, replace(product, upper=None, lower=None)),
             ('narrow', model, replace(product, lower=72, upper=76))]
    rows = []
    base_values = None
    for name, scenario_model, scenario_product in cases:
        estimate, values = price_range_accrual(scenario_product, scenario_model, n_paths=20_000,
                                             return_samples=True)
        if base_values is None:
            base_values = values
        delta = summarize(values-base_values)
        rows.append(dict(scenario=name, **asdict(estimate),
                         difference=delta.price, difference_se=delta.standard_error))
    save_table('sensitivity.csv', rows)
    bond = cir_bond(model.rub, 1)*product.notional
    print('Без границ: MC', rows[-2]['price'], 'CIR', bond, flush=True)

    dates, rates = load_cbr_rates('data/usd_rub_20201210_20211210.xml', model.valuation_date)
    historical_vol = estimate_fx_volatility(dates, rates)
    historical_model = replace(model, fx_vol=historical_vol)
    historical_price, historical_samples = price_range_accrual(
        product, historical_model, return_samples=True)
    delta = summarize(historical_samples-samples)
    save_table('historical_volatility.csv', [dict(
        observations=len(dates), first_date=dates[0], last_date=dates[-1],
        volatility=historical_vol, **asdict(historical_price),
        difference=delta.price, difference_se=delta.standard_error)])
    print('Историческая волатильность:', historical_vol, historical_price, flush=True)

    constant_model = replace(model, rub=CIR(.05, 1, .05, 0), usd=CIR(.02, 1, .02, 0))
    rows = []
    for lower, upper in [(70, 80), (70, None), (None, 80), (None, None), (72, 76)]:
        case = replace(product, lower=lower, upper=upper)
        mc = price_range_accrual(case, constant_model, n_paths=20_000)
        exact = constant_rate_price(case, model.spot, .05, .02, model.fx_vol)
        rows.append(dict(lower=lower, upper=upper, analytic=exact, **asdict(mc),
                         error=mc.price-exact))
    save_table('analytic_check.csv', rows)

    paths = simulate(model, product.end, n_paths=2000, seed=123)
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for ax, values, label in zip(axes, (paths.rub*100, paths.usd*100, paths.fx),
                                ('Ставка RUB, %', 'Ставка USD, %', 'USD/RUB')):
        ax.plot(paths.dates, values[:15].T, alpha=.35, linewidth=.7)
        ax.plot(paths.dates, values.mean(axis=0), color='black', label='Среднее')
        q = np.quantile(values, [.05, .95], axis=0)
        ax.fill_between(paths.dates, *q, alpha=.15, color='gray', label='Квантили 5% и 95%')
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
    axes[-1].axhline(70, linestyle='--', color='red')
    axes[-1].axhline(80, linestyle='--', color='red')
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / 'paths.png', dpi=160)
    plt.close(fig)

    sizes = np.array([1000, 5000, 20_000, 50_000, 100_000])
    estimates = [summarize(samples[:n]) for n in sizes]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].errorbar(sizes, [x.price for x in estimates],
                     yerr=[1.96*x.standard_error for x in estimates], fmt='o-')
    axes[0].set_xscale('log')
    axes[0].set_xlabel('Число траекторий')
    axes[0].set_ylabel('Цена и 95% интервал, руб.')
    steps = list(refinements)
    differences = [summarize(refinements[s]-refinements[8]) for s in steps]
    axes[1].errorbar(steps, [x.price for x in differences],
                     yerr=[1.96*x.standard_error for x in differences], fmt='o-')
    axes[1].axhline(0, color='gray', linewidth=.8)
    axes[1].set_xlabel('Шагов в день')
    axes[1].set_ylabel('Разность с шагом 1/8 дня, руб.')
    for ax in axes:
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(OUTPUT / 'convergence.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(samples/product.notional, bins=40, density=True)
    ax.set_xlabel('Дисконтированная выплата / номинал')
    ax.set_ylabel('Плотность')
    fig.tight_layout()
    fig.savefig(OUTPUT / 'payoffs.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    main()
