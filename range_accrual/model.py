"""CIR или Васичек для ставок и логарифмическая схема для USD/RUB."""
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np


@dataclass(frozen=True)
class CIR:
    initial: float
    kappa: float
    theta: float
    sigma: float

    def __post_init__(self):
        values = (self.initial, self.kappa, self.theta, self.sigma)
        if not np.all(np.isfinite(values)) or min(values) < 0 or self.kappa == 0:
            raise ValueError("Параметры CIR должны быть конечными, неотрицательными; kappa > 0")

    @property
    def feller_ratio(self):
        return np.inf if self.sigma == 0 else 2 * self.kappa * self.theta / self.sigma**2


@dataclass(frozen=True)
class Vasicek:
    initial: float
    kappa: float
    theta: float
    sigma: float

    def __post_init__(self):
        if not np.all(np.isfinite((self.initial, self.kappa, self.theta, self.sigma))):
            raise ValueError("Параметры Васичека должны быть конечными")
        if self.kappa <= 0 or self.sigma < 0:
            raise ValueError("Нужны kappa > 0 и sigma >= 0")

    @classmethod
    def from_cir(cls, rate):
        # Согласуем начальную дисперсию приращений, сохранив дрейф.
        return cls(rate.initial, rate.kappa, rate.theta, rate.sigma*np.sqrt(rate.initial))


@dataclass(frozen=True)
class Model:
    valuation_date: date = date(2021, 12, 10)
    spot: float = 73.5998
    rub: CIR | Vasicek = CIR(0.075, 1.0, 0.075, 0.08)
    usd: CIR | Vasicek = CIR(0.00125, 0.7, 0.0025, 0.025)
    fx_vol: float = 0.12
    correlation: tuple = ((1., 0.2, 0.3), (0.2, 1., -0.1), (0.3, -0.1, 1.))

    def __post_init__(self):
        if not isinstance(self.valuation_date, date):
            raise ValueError("Нужна дата начальных условий")
        if not np.isfinite(self.spot) or self.spot <= 0:
            raise ValueError("Начальный курс должен быть положительным")
        if not np.isfinite(self.fx_vol) or self.fx_vol < 0:
            raise ValueError("Волатильность должна быть неотрицательной")
        corr = np.asarray(self.correlation, dtype=float)
        if (corr.shape != (3, 3) or not np.all(np.isfinite(corr))
                or not np.allclose(corr, corr.T) or not np.allclose(np.diag(corr), 1)):
            raise ValueError("Нужна симметричная корреляционная матрица 3 x 3 с единицами на диагонали")
        if np.linalg.eigvalsh(corr).min() <= 0:
            raise ValueError("Корреляционная матрица должна быть положительно определенной")


@dataclass
class Paths:
    dates: tuple
    rub: np.ndarray
    usd: np.ndarray
    fx: np.ndarray
    discount: np.ndarray


def positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} должно быть положительным целым")


def simulate(model, end_date, n_paths=5000, steps_per_day=1, seed=42, coupling_steps=None):
    """Вернуть дневные значения, включая начало. Время измеряется по ACT/365.

    coupling_steps задает общую мелкую сетку шума для сравнения разных шагов.
    Все параметры ставок заданы сразу под рублевой риск-нейтральной мерой.
    """
    positive_integer(n_paths, "n_paths")
    positive_integer(steps_per_day, "steps_per_day")
    fine = steps_per_day if coupling_steps is None else coupling_steps
    positive_integer(fine, "coupling_steps")
    if fine % steps_per_day:
        raise ValueError("coupling_steps должно делиться на steps_per_day")
    days = (end_date - model.valuation_date).days
    if days <= 0:
        raise ValueError("Конечная дата должна быть позже начальной")
    rng = np.random.default_rng(seed)
    chol = np.linalg.cholesky(model.correlation)
    shape = (n_paths, days + 1)
    rub, usd, fx, discount = [np.empty(shape) for _ in range(4)]
    rub[:, 0], usd[:, 0], fx[:, 0], discount[:, 0] = model.rub.initial, model.usd.initial, model.spot, 1.
    # Внутреннее состояние CIR может быть отрицательным. Оно не обрезается:
    # full truncation заменяет на ноль только аргументы дрейфа и диффузии.
    x = np.full(n_paths, model.rub.initial, dtype=float)
    y = np.full(n_paths, model.usd.initial, dtype=float)
    log_s = np.full(n_paths, np.log(model.spot))
    integral = np.zeros(n_paths)
    dt = 1 / (365 * steps_per_day)
    rub_is_cir = isinstance(model.rub, CIR)
    usd_is_cir = isinstance(model.usd, CIR)
    for day in range(1, days + 1):
        noise = rng.standard_normal((n_paths, fine, 3)) @ chol.T
        dw = noise.reshape(n_paths, steps_per_day, fine // steps_per_day, 3).sum(axis=2)
        dw *= np.sqrt(1 / (365 * fine))
        for step in range(steps_per_day):
            r = np.maximum(x, 0) if rub_is_cir else x.copy()
            u = np.maximum(y, 0) if usd_is_cir else y.copy()
            log_s += (r - u - model.fx_vol**2 / 2) * dt + model.fx_vol * dw[:, step, 2]
            integral += r * dt
            x += model.rub.kappa * (model.rub.theta - r) * dt + model.rub.sigma * (np.sqrt(r) if rub_is_cir else 1) * dw[:, step, 0]
            y += model.usd.kappa * (model.usd.theta - u) * dt + model.usd.sigma * (np.sqrt(u) if usd_is_cir else 1) * dw[:, step, 1]
        rub[:, day] = np.maximum(x, 0) if rub_is_cir else x
        usd[:, day] = np.maximum(y, 0) if usd_is_cir else y
        fx[:, day], discount[:, day] = np.exp(log_s), np.exp(-integral)
    dates = tuple(model.valuation_date + timedelta(days=i) for i in range(days + 1))
    return Paths(dates, rub, usd, fx, discount)


def cir_bond(rate, maturity):
    """Аналитическая цена бескупонной облигации CIR с номиналом 1."""
    if maturity < 0:
        raise ValueError("Срок должен быть неотрицательным")
    k, theta, sigma, r = rate.kappa, rate.theta, rate.sigma, rate.initial
    if sigma == 0:
        integral = theta * maturity + (r - theta) * (-np.expm1(-k * maturity)) / k
        return np.exp(-integral)
    gamma = np.sqrt(k*k + 2*sigma*sigma)
    decay = np.exp(-gamma*maturity)
    denominator = (gamma + k)*(1-decay) + 2*gamma*decay
    b = 2*(1-decay)/denominator
    log_a = 2*k*theta/sigma**2 * (np.log(2*gamma/denominator) + (k-gamma)*maturity/2)
    return np.exp(log_a-b*r)


def vasicek_bond(rate, maturity):
    """Цена облигации с номиналом 1 в непрерывной модели Васичека."""
    if maturity < 0:
        raise ValueError("Срок должен быть неотрицательным")
    k, theta, sigma, r = rate.kappa, rate.theta, rate.sigma, rate.initial
    b = -np.expm1(-k*maturity)/k
    log_a = (theta-sigma**2/(2*k*k))*(b-maturity)-sigma**2*b*b/(4*k)
    return np.exp(log_a-b*r)
