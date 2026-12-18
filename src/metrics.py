"""Метрики детекции аномалий и самопроверка."""

# Набор метрик един для бейзлайнов, ZS/FT MOMENT и extended-таблиц.
# tau всегда с validation; adj_best_f1 может прийти из сетки раздела 7.
# PA-метрики отдельно от point-F1 — иначе смешиваем разные определения.

from __future__ import annotations

from typing import Any

import numpy as np
from src.timing import timed

from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

try:
    from momentfm.utils.anomaly_detection_metrics import (
        adjbestf1,
        adjust_predicts,
    )
except ImportError:

    # Нет momentfm — копируем PA/adjbestf1 локально, чтобы CI не ломался.
    # Порог adjbestf1 ищем только по train-free score на тесте (как в MOMENT).
    # Самопроверка metrics_self_check ловит регрессию fallback-реализации.

    def _f1_score_pa(predict, actual):
        """F1 с бинарными предсказаниями после point-adjustment (fallback)."""
        # Микро-F1 по точкам после PA — согласовано с adjbestf1 в momentfm.
        tp = np.sum(predict * actual)
        fp = np.sum(predict * (1 - actual))
        fn = np.sum((1 - predict) * actual)
        precision = tp / (tp + fp + 0.00001)
        recall = tp / (tp + fn + 0.00001)
        return 2 * precision * recall / (precision + recall + 0.00001)

    def adjust_predicts(
        score, label, threshold=None, pred=None, calc_latency=False
    ):
        """Локальная копия point-adjustment из momentfm (fallback)."""
        score = np.asarray(score)
        # Расширение предсказаний назад по сегменту истинной аномалии
        label = np.asarray(label)
        if pred is None:
            predict = score < threshold
        else:
            predict = pred.copy()
        actual = label > 0.1
        anomaly_state = False
        for i in range(len(score)):
            # Вход в аномалию: дотягиваем pred назад до начала сегмента метки.
            if actual[i] and predict[i] and not anomaly_state:
                anomaly_state = True
                for j in range(i, 0, -1):
                    if not actual[j]:
                        break
                    if not predict[j]:
                        predict[j] = True
            elif not actual[i]:
                anomaly_state = False
            # Внутри размеченной аномалии все точки pred=True — правило PA.
            if anomaly_state:
                predict[i] = True
        return predict

    def adjbestf1(y_true, y_scores, n_splits=100):
        """Локальная копия adjusted best F1 (fallback без momentfm)."""
        # Равномерная сетка τ по диапазону score — как в reference adjbestf1.
        thresholds = np.linspace(y_scores.min(), y_scores.max(), n_splits)
        best = 0.0
        for threshold in thresholds:
            y_pred = y_scores >= threshold
            y_pred = adjust_predicts(
                score=y_scores,
                label=(y_true > 0),
                pred=y_pred,
                threshold=None,
            )
            best = max(best, _f1_score_pa(y_pred, y_true))
        return best


def _point_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Точечные precision, recall и F1."""
    return {
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }


def _pa_metrics(y: np.ndarray, s: np.ndarray, tau: float) -> dict[str, float]:
    """Метрики с point-adjustment при пороге tau."""
    y_pred = (s >= tau).astype(np.int64)
    # Point-adjust и ручной расчёт precision/recall/F1
    y_adj = adjust_predicts(
        score=s,
        label=(y > 0).astype(np.float64),
        pred=y_pred,
        threshold=None,
        calc_latency=False,
    ).astype(np.int64)
    tp = np.sum(y_adj * y)
    fp = np.sum(y_adj * (1 - y))
    fn = np.sum((1 - y_adj) * y)
    precision = tp / (tp + fp + 1e-5)
    recall = tp / (tp + fn + 1e-5)
    f1 = 2 * precision * recall / (precision + recall + 1e-5)
    return {
        "pa_precision": float(precision),
        "pa_recall": float(recall),
        "pa_f1": float(f1),
    }


def evaluate_scores(
    y: np.ndarray,
    s: np.ndarray,
    tau: float,
    anomaly_global: tuple[int, int] | None = None,
    test_start: int | None = None,
    adj_best_f1_value: float | None = None,
) -> dict[str, Any]:
    """Считает набор метрик для одной тестовой части.

    Параметры:
        y: метки 0/1 тестовой части.
        s: anomaly score той же длины.
        tau: порог с validation.
        anomaly_global: глобальные границы аномалии для UCR-hit.
        test_start: глобальный индекс начала test.
        adj_best_f1_value: если задано, не пересчитывать adjbestf1.
    Возвращает:
        Словарь метрик.
    """
    y = np.asarray(y).astype(np.int64)
    s = np.asarray(s).astype(np.float64)

    # Пороговая бинаризация и adjbestf1 (или значение из сетки)
    # timed на adjbestf1 — узкое место extended/grid на длинных тестах.
    pred = (s >= tau).astype(np.int64)
    if adj_best_f1_value is not None:
        adj = float(adj_best_f1_value)
    else:
        with timed("metric_adjbestf1", n_test_points=len(y)):
            adj = float(adjbestf1(y, s))
    out: dict[str, Any] = {
        "tau": float(tau),
        "adj_best_f1": adj,
        **_point_metrics(y, pred),
    }

    # Кривые ранжирования и UCR-hit по пику score
    # Один класс в y — AUC не определён; nan явно сигналит в сводных таблицах.
    if len(np.unique(y)) > 1:
        out["auc_roc"] = float(roc_auc_score(y, s))
        out["auc_pr"] = float(average_precision_score(y, s))
    else:
        out["auc_roc"] = float("nan")
        out["auc_pr"] = float("nan")

    out.update(_pa_metrics(y, s, tau))

    if anomaly_global is not None and test_start is not None:
        # ucr_hit: пик score в окне ±100 вокруг размеченной аномалии UCR.
        a0, a1 = anomaly_global
        loc_start = a0 - test_start
        loc_end = a1 - test_start
        lo = max(0, loc_start - 100)
        hi = min(len(s) - 1, loc_end + 100)
        peak = int(np.argmax(s))
        out["ucr_hit"] = int(lo <= peak <= hi)
    else:
        out["ucr_hit"] = 0

    return out


def metrics_self_check() -> dict[str, bool]:
    """Самопроверка метрик на игрушечных score.

    Возвращает:
        Словарь passed -> bool по проверкам.
    """
    # Игрушечные метки и почти идеальный score для контроля AUC-PR/F1.
    n = 200
    y = np.zeros(n, dtype=np.int64)
    y[100:120] = 1
    s_perfect = y.astype(np.float64) + np.random.default_rng(0).normal(
        0, 0.01, n
    )
    s_perfect = np.clip(s_perfect, 0, None)

    m_perfect = evaluate_scores(y, s_perfect, tau=0.5)
    checks = {
        "perfect_auc_pr": m_perfect["auc_pr"] > 0.99,
        "perfect_pa_f1": m_perfect["pa_f1"] > 0.99,
    }

    # Случайный score: AUC-ROC должен быть около 0.5.
    s_random = np.random.default_rng(1).random(n)
    m_rand = evaluate_scores(y, s_random, tau=np.median(s_random))
    checks["random_auc_near_half"] = 0.3 < m_rand["auc_roc"] < 0.7
    return checks
