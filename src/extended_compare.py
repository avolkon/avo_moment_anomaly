"""Расширенное сравнение score × порог (раздел 7)."""

from __future__ import annotations

import itertools
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import f1_score

from src.metrics import adjbestf1
from src.scores import score_from_recon, threshold_from_val
from src.synthetic import inject_reversed_anomaly

SCORE_KINDS = ["se", "ae", "se_smooth64", "window_mse", "interleaved"]
THRESHOLD_RULES = ["max", "q999", "q99", "mean3std"]


def build_score_variants(
    x: np.ndarray,
    x_hat: np.ndarray,
    interleaved_scores: np.ndarray | None = None,
) -> Dict[str, np.ndarray]:
    """Строит варианты score для основного ряда.

    Параметры:
        x: наблюдаемый ряд части.
        x_hat: реконструкция.
        interleaved_scores: опционально score из 4-pass masking.
    Возвращает:
        Словарь kind -> score.
    """
    from src.scores import window_mse_score

    out = {
        "se": score_from_recon(x, x_hat, kind="se"),
        "ae": score_from_recon(x, x_hat, kind="ae"),
        "se_smooth64": score_from_recon(x, x_hat, kind="se", smooth=64),
        "window_mse": window_mse_score(x, x_hat, win=512),
    }
    if interleaved_scores is not None:
        out["interleaved"] = interleaved_scores
    return out


def select_best_score_threshold_val(
    val_x: np.ndarray,
    score_variants_val: Dict[str, np.ndarray],
    seed: int = 42,
) -> tuple[str, str]:
    """Выбирает лучшую пару score×порог по F1 на val с синтетической аномалией.

    Параметры:
        val_x: validation ряд (без синтетики в score — синтетика в labels).
        score_variants_val: score на val для каждого kind.
        seed: seed вставки.
    Возвращает:
        (kind, threshold_rule).
    """
    val_y = np.zeros(len(val_x), dtype=np.int64)
    _, val_y_syn = inject_reversed_anomaly(val_x.copy(), val_y.copy(), seed=seed)

    best = ("se", "max")
    best_f1 = -1.0
    for kind, s in score_variants_val.items():
        for rule in THRESHOLD_RULES:
            tau = threshold_from_val(s, rule)
            pred = (s >= tau).astype(np.int64)
            f1 = f1_score(val_y_syn, pred, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best = (kind, rule)
    return best


def grid_extended_rows(
    method_tag: str,
    val_scores_map: Dict[str, np.ndarray],
    test_scores_map: Dict[str, np.ndarray],
    test_y: np.ndarray,
    evaluate_fn,
) -> List[Dict[str, Any]]:
    """Формирует строки таблицы extended для всех пар score×порог на тесте.

    Параметры:
        method_tag: ZS или FT.
        val_scores_map: score на val по kind.
        test_scores_map: score на test по kind.
        test_y: метки теста.
        evaluate_fn: функция оценки метрик.
    Возвращает:
        Список словарей-строк.
    """
    rows = []
    adj_cache: dict[str, float] = {}
    for kind, rule in itertools.product(SCORE_KINDS, THRESHOLD_RULES):
        if kind not in val_scores_map:
            continue
        tau = threshold_from_val(val_scores_map[kind], rule)
        if kind not in adj_cache:
            adj_cache[kind] = float(adjbestf1(test_y, test_scores_map[kind]))
        m = evaluate_fn(test_y, test_scores_map[kind], tau, adj_cache[kind])
        rows.append(
            {
                "method": method_tag,
                "score_kind": kind,
                "threshold_rule": rule,
                **m,
            }
        )
    return rows