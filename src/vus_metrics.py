"""VUS / range-AUC: tsad или своя реализация (Paparrizos et al. 2022)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_curve

VUS_IMPLEMENTATION = "paparrizos_range_auc_local"

# VUS оценивает ранжирование на скользящих окнах — устойчивее к сдвигу τ.
# tsad предпочтителен; локальный fallback нужен для CI без тяжёлой зависимости.
# Окна без обоих классов пропускаем — иначе AUC на константной метке врёт.


def _sliding_range_auc(
    y_true: np.ndarray,
    scores: np.ndarray,
    window: int,
    curve: str,
) -> float:
    """Среднее AUC по скользящим окнам длины window (range-AUC)."""
    # Окна с шагом window//4; пропуск сегментов без обоих классов.
    y = np.asarray(y_true).astype(np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n = len(y)
    if window <= 0 or n < window or y.sum() == 0:
        return float("nan")
    vals = []
    # Шаг window//4 перекрывает окна — усреднение ближе к интегралу по позиции.
    for start in range(0, n - window + 1, max(1, window // 4)):
        yt = y[start : start + window]
        sc = s[start : start + window]
        if len(np.unique(yt)) < 2:
            continue
        if curve == "roc":
            fpr, tpr, _ = roc_curve(yt, sc)
            vals.append(auc(fpr, tpr))
        else:
            prec, rec, _ = precision_recall_curve(yt, sc)
            vals.append(auc(rec, prec))
    # nan при пустом vals — короткий ряд или нет валидных окон после фильтра.
    return float(np.mean(vals)) if vals else float("nan")


def vus_roc(
    y_true: np.ndarray, scores: np.ndarray, max_window: int | None = None
) -> float:
    """VUS-ROC (range-AUC): медиана AUC по окнам до max_window."""
    try:
        from tsad.vus.metrics import get_range_vus_roc

        VUS_IMPLEMENTATION = "tsad"  # noqa: F841
        return float(get_range_vus_roc(y_true, scores, max_window or 100))
    except Exception:
        w = max_window or min(500, max(50, len(y_true) // 20))
        return _sliding_range_auc(y_true, scores, w, "roc")


def vus_pr(
    y_true: np.ndarray, scores: np.ndarray, max_window: int | None = None
) -> float:
    """VUS-PR (range-AUC-PR), если tsad недоступен — локальный range-AUC."""
    # try/import tsad — отсутствие пакета не роняет основной пайплайн.
    try:
        from tsad.vus.metrics import get_range_vus_pr

        return float(get_range_vus_pr(y_true, scores, max_window or 100))
    except Exception:
        w = max_window or min(500, max(50, len(y_true) // 20))
        return _sliding_range_auc(y_true, scores, w, "pr")


def vus_backend_name() -> str:
    """Имя бэкенда VUS для отчёта."""
    try:
        import tsad  # noqa: F401

        return "tsad"
    except ImportError:
        return "paparrizos_range_auc_local"
