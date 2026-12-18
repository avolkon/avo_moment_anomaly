"""Синтетическая аномалия на копии validation для выбора BB и раздела 7."""

from __future__ import annotations

import numpy as np

# Синтетика только на копии val — тест UCR остаётся нетронутым для метрик.
# Обращённый фрагмент ломает порядок — детектируемо без разметки UCR.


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
    # Позиция вставки фиксируем seed, чтобы BB и раздел 7 были воспроизводимы.
    rng = np.random.default_rng(seed)
    length = len(values)
    if fragment_len >= length:
        raise ValueError("fragment_len должен быть меньше длины ряда")
    pos = int(rng.integers(0, length - fragment_len))
    fragment = values[pos : pos + fragment_len]
    # Обращённый фрагмент — синтетическая аномалия только на val-копии.
    values[pos : pos + fragment_len] = fragment[::-1]
    labels[pos : pos + fragment_len] = 1
    return values, labels


def values_with_synthetic_val(
    values: np.ndarray,
    val_slice: slice,
    fragment_len: int = 800,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Копия полного ряда с синтетической аномалией только на validation.

    Параметры:
        values: стандартизованный ряд.
        val_slice: срез validation.
        fragment_len: длина вставки.
        seed: seed позиции.
    Возвращает:
        (values_syn, val_labels_syn) — метки только для val-части.
    """
    # Подмена только val_slice: fit/test для scaler остаются оригинальными.
    val_x = values[val_slice].copy()
    val_y = np.zeros(len(val_x), dtype=np.int64)
    val_x_syn, val_y_syn = inject_reversed_anomaly(
        val_x, val_y, fragment_len=fragment_len, seed=seed
    )
    out = values.copy()
    out[val_slice] = val_x_syn
    return out, val_y_syn
