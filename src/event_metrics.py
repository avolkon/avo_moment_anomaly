"""Событийные precision / recall / F1 для детекции аномалий."""

from __future__ import annotations

import numpy as np

# Событийные метрики: аномалия = связный сегмент, не отдельная точка.
# FP-событие — предсказанный сегмент без пересечения с разметкой.
# Дополняет point-F1: ловит «рваные» срабатывания внутри одной аномалии.


def _connected_segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """Список (start, end) включительно для связных True-сегментов."""
    mask = np.asarray(mask, dtype=bool)
    # Линейный проход O(n): границы сегментов нужны для event-P/R.
    segs: list[tuple[int, int]] = []
    i = 0
    n = len(mask)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and mask[j + 1]:
            j += 1
        segs.append((i, j))
        i = j + 1
    return segs


def event_precision_recall_f1(
    y_true: np.ndarray,
    scores: np.ndarray,
    tau: float,
) -> dict[str, float]:
    """Событие=аномалия; детект при точке ≥ τ; FP — pred вне y."""
    # Связные сегменты; recall по событиям, precision по ложным сраб.
    y = np.asarray(y_true).astype(np.int64) > 0
    pred = np.asarray(scores, dtype=np.float64) >= tau

    anomaly_events = _connected_segments(y)
    detected = 0
    for a0, a1 in anomaly_events:
        # Одна точка ≥τ внутри сегмента — событие считаем обнаруженным.
        if np.any(pred[a0 : a1 + 1]):
            detected += 1
    n_events = len(anomaly_events)
    recall = detected / n_events if n_events else 0.0

    pred_segs = _connected_segments(pred)
    fp = 0
    for p0, p1 in pred_segs:
        # Pred-сегмент без истинной метки — отдельное ложное событие (FP).
        if not np.any(y[p0 : p1 + 1]):
            fp += 1
    tp_events = detected
    precision = tp_events / (tp_events + fp) if (tp_events + fp) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "event_precision": float(precision),
        "event_recall": float(recall),
        "event_f1": float(f1),
        "n_anomaly_events": float(n_events),
        "n_fp_events": float(fp),
    }
