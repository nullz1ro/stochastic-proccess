"""Оценка постоянной волатильности по историческим курсам ЦБ."""
from datetime import datetime
import xml.etree.ElementTree as ET

import numpy as np


def load_cbr_rates(filename, cutoff):
    """Прочитать даты действия официальных курсов, исключив будущие данные."""
    root = ET.parse(filename).getroot()
    if root.tag != 'ValCurs' or root.attrib.get('ID') != 'R01235':
        raise ValueError('Ожидается архив ЦБ для доллара США, код R01235')
    rows = []
    for record in root.findall('Record'):
        day = datetime.strptime(record.attrib['Date'], '%d.%m.%Y').date()
        if day <= cutoff:
            value = float(record.findtext('Value').replace(',', '.'))
            nominal = float(record.findtext('Nominal').replace(',', '.'))
            rows.append((day, value / nominal))
    rows.sort()
    if len(rows) < 3:
        raise ValueError('Для оценки нужны хотя бы три наблюдения')
    dates, rates = zip(*rows)
    if len(set(dates)) != len(dates):
        raise ValueError('В архиве есть повторяющиеся даты')
    return dates, np.asarray(rates)


def estimate_fx_volatility(dates, rates):
    """Учесть неравные календарные интервалы в модели логарифма GBM.

    Исторический дрейф оценивается только для центрирования приращений,
    в риск-нейтральную симуляцию передается одна волатильность.
    """
    rates = np.asarray(rates, dtype=float)
    if rates.ndim != 1 or len(rates) != len(dates) or len(rates) < 3:
        raise ValueError('Нужны одинаковые длины дат и курсов, минимум три точки')
    if not np.all(np.isfinite(rates)) or np.any(rates <= 0):
        raise ValueError('Курсы должны быть конечными и положительными')
    dt = np.array([(b-a).days/365 for a, b in zip(dates[:-1], dates[1:])])
    if np.any(dt <= 0):
        raise ValueError('Даты должны строго возрастать')
    returns = np.diff(np.log(rates))
    drift = returns.sum()/dt.sum()
    residuals = (returns-drift*dt)/np.sqrt(dt)
    return float(np.sqrt(np.sum(residuals**2)/(len(returns)-1)))
