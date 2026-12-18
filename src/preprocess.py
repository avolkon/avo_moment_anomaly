"""Нормализация рядов: StandardScaler только на fit-части."""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler


def fit_scaler(values: np.ndarray, fit_slice: slice) -> StandardScaler:
    """Обучает StandardScaler на fit-части ряда.

    Параметры:
        values: полный ряд.
        fit_slice: срез fit для fit scaler.
    Возвращает:
        Обученный StandardScaler.
    """
    # Обучение только на fit — без статистики val/test (защита от утечки).
    scaler = StandardScaler()
    scaler.fit(values[fit_slice].reshape(-1, 1))
    return scaler


def transform_series(values: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    """Применяет scaler ко всему ряду и возвращает 1d массив.

    Параметры:
        values: исходный ряд.
        scaler: обученный scaler.
    Возвращает:
        Стандартизованный ряд float64.
    """
    return scaler.transform(values.reshape(-1, 1)).ravel().astype(np.float64)
