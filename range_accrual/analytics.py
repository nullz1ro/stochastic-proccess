"""Независимая формула Range Accrual при постоянных ставках."""
import numpy as np
from scipy.special import ndtr


def constant_rate_price(product, spot, rub_rate, usd_rate, fx_vol):
    """Математическое ожидание дневной выплаты из логнормальных вероятностей."""
    if not np.all(np.isfinite([spot, rub_rate, usd_rate, fx_vol])) or spot <= 0 or fx_vol < 0:
        raise ValueError('Нужны конечные параметры, spot > 0 и fx_vol >= 0')
    days = (product.end-product.start).days
    times = np.arange(1, days+1)/365
    mean = np.log(spot)+(rub_rate-usd_rate-fx_vol**2/2)*times
    if fx_vol == 0:
        rates = spot*np.exp((rub_rate-usd_rate)*times)
        probabilities = np.ones(days, dtype=bool)
        if product.lower is not None:
            probabilities &= rates >= product.lower
        if product.upper is not None:
            probabilities &= rates <= product.upper
    else:
        sd = fx_vol*np.sqrt(times)
        def cdf(bound, missing):
            if bound is None:
                return np.full(days, missing)
            if bound <= 0:
                return np.zeros(days)
            return ndtr((np.log(bound)-mean)/sd)
        probabilities = cdf(product.upper, 1)-cdf(product.lower, 0)
    return float(product.notional*np.exp(-rub_rate*times[-1])*probabilities.mean())
