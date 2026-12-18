"""Оценка периода ряда по автокорреляции (fit-часть)."""

from __future__ import annotations

import numpy as np

# Период по ACF на fit — гиперпараметр визуализации, не подбираем по val/test.
# acf_argmax_band в run_config фиксирует полосу lag для сравнимости прогонов.


def estimate_period_acf(
    x: np.ndarray,
    min_lag: int = 10,
    max_lag: int | None = None,
) -> int:
    """Период = lag с максимальной ACF на [min_lag, max_lag].

    Правило зафиксировано в run_config (acf_argmax_band).
    """
    # Нормализация ряда и поиск lag с максимальной автокорреляцией в полосе.
    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x)
    n = len(x)
    if max_lag is None:
        max_lag = min(n // 4, 5000)
    max_lag = max(min_lag + 1, max_lag)
    var = np.dot(x, x) / max(n, 1)
    if var < 1e-12:
        return min_lag
    # Плоский ряд: max_lag бессмысленен — возвращаем нижнюю границу полосы.
    best_lag = min_lag
    best_acf = -1.0
    for lag in range(min_lag, max_lag + 1):
        denom = var * (n - lag)
        if denom <= 0.0:
            continue
        # ACF через dot — корреляция при уже центрированном ряде x.
        acf = np.dot(x[:-lag], x[lag:]) / denom
        if acf > best_acf:
            best_acf = acf
            best_lag = lag
    return int(best_lag)
