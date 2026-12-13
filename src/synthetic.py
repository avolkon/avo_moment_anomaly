"""Синтетическая аномалия на копии validation для выбора BB и раздела 7."""

from __future__ import annotations

import numpy as np


def inject_reversed_anomaly(
    values: np.ndarray,
    labels: np.ndarray,
    fragment_len: int = 800,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Вставляет обращённый по времени фрагмент как синтетическую аномалию.

    Параметры:
        values: копия ряда (обычно val-часть).
        labels: копия меток (изначально нули).
        fragment_len: длина вставляемого фрагмента.
        seed: seed выбора позиции вставки.
    Возвращает:
        (values_new, labels_new) с одной аномальной зоной.
    """
    values = values.copy()
    labels = labels.copy()
    rng = np.random.default_rng(seed)
    length = len(values)
    if fragment_len >= length:
        raise ValueError("fragment_len должен быть меньше длины ряда")
    pos = int(rng.integers(0, length - fragment_len))
    fragment = values[pos : pos + fragment_len]
    values[pos : pos + fragment_len] = fragment[::-1]
    labels[pos : pos + fragment_len] = 1
    return values, labels