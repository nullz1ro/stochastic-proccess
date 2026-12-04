"""Отдельный модуль прайсинга с выплатой в конце срока в рублях."""
from dataclasses import dataclass
from datetime import date

import numpy as np
from .model import Model, simulate, positive_integer


@dataclass(frozen=True)
class Product:
    upper: float | None
    lower: float | None
    notional: float
    start: date
    end: date

    def __post_init__(self):
        if not isinstance(self.start, date) or not isinstance(self.end, date) or self.end <= self.start:
            raise ValueError("Нужны даты start < end")
        if not np.isfinite(self.notional) or self.notional < 0:
            raise ValueError("Номинал должен быть конечным и неотрицательным")
        for bound in (self.lower, self.upper):
            if bound is not None and not np.isfinite(bound):
                raise ValueError("Отсутствующую границу задайте как None")
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise ValueError("Нижняя граница не может превышать верхнюю")


@dataclass(frozen=True)
class Estimate:
    price: float
    standard_error: float
    ci_low: float
    ci_high: float
    n_paths: int


def summarize(values):
    values = np.asarray(values)
    if values.ndim != 1 or len(values) < 2 or not np.all(np.isfinite(values)):
        raise ValueError("Нужны минимум две конечные выплаты")
    mean = float(values.mean())
    se = float(values.std(ddof=1) / np.sqrt(len(values)))
    return Estimate(mean, se, mean - 1.96 * se, mean + 1.96 * se, len(values))


def discounted_payoffs(product, paths):
    """Дневные наблюдения (start, end], обе границы включены."""
    if paths.dates[0] != product.start or paths.dates[-1] != product.end:
        raise ValueError("Даты траекторий и продукта должны совпадать")
    observed = paths.fx[:, 1:]
    inside = np.ones(observed.shape, dtype=bool)
    if product.lower is not None:
        inside &= observed >= product.lower
    if product.upper is not None:
        inside &= observed <= product.upper
    return product.notional * inside.mean(axis=1) * paths.discount[:, -1]


def price_range_accrual(product, model=None, n_paths=100_000, steps_per_day=1,
                        seed=20211210, batch_size=5000, coupling_steps=None,
                        return_samples=False):
    """Принимает Product или список [upper, lower, notional, start, end].

    Пакеты ограничивают память. Фиксированные seed и размер пакета дают
    воспроизводимый результат. CI учитывает только ошибку Монте-Карло.
    """
    if not isinstance(product, Product):
        product = Product(*product)
    model = Model() if model is None else model
    if product.start != model.valuation_date:
        raise ValueError("Начало сделки должно совпадать с датой начальных условий модели")
    positive_integer(n_paths, "n_paths")
    positive_integer(batch_size, "batch_size")
    if n_paths < 2:
        raise ValueError("Для оценки ошибки нужны минимум две траектории")
    seeds = np.random.SeedSequence(seed).spawn((n_paths + batch_size - 1) // batch_size)
    samples = []
    for i, batch_seed in enumerate(seeds):
        count = min(batch_size, n_paths - i * batch_size)
        paths = simulate(model, product.end, count, steps_per_day, batch_seed, coupling_steps)
        samples.append(discounted_payoffs(product, paths))
    values = np.concatenate(samples)
    result = summarize(values)
    return (result, values) if return_samples else result
