"""Бейзлайны B0–B2 и выбор лучшего по validation с синтетической аномалией."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score

from src.config import BASELINE_ORDER, RESULTS_DIR, SEED
from src.metrics import evaluate_scores
from src.scores import score_from_recon, threshold_from_val
from src.synthetic import inject_reversed_anomaly

# B0–B2 — дешёвые ориентиры перед MOMENT; выбор по val с синтетикой.
# Синтетическая вставка даёт метки на val без утечки тестовой аномалии UCR.
# AUC-PR на синтетике сопоставим между методами с разной шкалой score.
# Отчёт bb_selection_val фиксирует таблицу выбора для аудита протокола.
# При равном PR предпочитаем метод раньше в BASELINE_ORDER — детерминизм.
# Порог tau всегда с val; тест оценивается только через evaluate_scores.
# B2 дороже B0/B1: подокна и max-агрегация имитируют локальные отклонения.
# IsolationForest на подокнах — согласованный бейзлайн с оконным MOMENT.
# tie-break по порядку в BASELINE_ORDER избегает хаотичного выбора BB.
# CSV bb_selection_val — артефакт воспроизводимости отчёта по разделу BB.
# fit_slice для B0/B2: статистики и IF не должны видеть val/test.


def score_b0_zscore(values: np.ndarray, fit_slice: slice) -> np.ndarray:
    """B0: |z-score| каждой точки относительно fit.

    Параметры:
        values: стандартизованный или сырой ряд (уже scaled в пайплайне).
        fit_slice: срез fit для статистик при необходимости.
    Возвращает:
        Score на всём ряду.
    """
    # values уже StandardScaler-нормированы → |x|
    return np.abs(values).astype(np.float64)


def score_b1_moving_average(
    values: np.ndarray, window: int = 25
) -> np.ndarray:
    """B1: квадрат ошибки центрированного скользящего среднего.

    Параметры:
        values: ряд.
        window: ширина окна MA.
    Возвращает:
        Score SE(x, MA).
    """
    kernel = np.ones(window, dtype=np.float64) / window
    ma = np.convolve(values, kernel, mode="same")
    return score_from_recon(values, ma, kind="se")


def score_b2_isolation_forest(
    values: np.ndarray,
    fit_slice: slice,
    sub_len: int = 64,
    stride: int = 4,
) -> np.ndarray:
    """B2: Isolation Forest на подокнах; score точки — max по окнам.

    Параметры:
        values: ряд длины L.
        fit_slice: срез fit для обучения IF.
        sub_len: длина подокна.
        stride: шаг извлечения подокон на fit.
    Возвращает:
        Score на всём ряде (выше — аномальнее).
    """
    # Подокна fit обучают Isolation Forest; на инференсе — max score.
    # stride на fit сжимает число окон — ускорение без смены семантики IF.
    # score_samples отрицательный: инвертируем, чтобы выше = аномальнее.
    fit_vals = values[fit_slice]
    subs = []
    for start in range(0, len(fit_vals) - sub_len + 1, stride):
        subs.append(fit_vals[start : start + sub_len])
    X = np.asarray(subs, dtype=np.float64)
    clf = IsolationForest(n_estimators=200, random_state=SEED)
    clf.fit(X)

    length = len(values)
    point_scores = np.zeros(length, dtype=np.float64)
    infer_stride = stride
    starts = list(range(0, max(1, length - sub_len + 1), infer_stride))
    if not starts:
        return point_scores
    # Хвостовое окно — иначе правый край ряда не получит score от IF.
    if starts[-1] != length - sub_len and length >= sub_len:
        starts.append(length - sub_len)
    batch_starts = []
    batch_X = []
    for start in starts:
        batch_starts.append(start)
        batch_X.append(values[start : start + sub_len])
    X = np.asarray(batch_X, dtype=np.float64)
    # Батчи score_samples ограничивают пик RAM на длинных рядах панели.
    chunk = 2048
    for i in range(0, len(X), chunk):
        raw = -clf.score_samples(X[i : i + chunk])
        for start, r in zip(batch_starts[i : i + chunk], raw):
            point_scores[start : start + sub_len] = np.maximum(
                point_scores[start : start + sub_len], r
            )
    return point_scores


BASELINE_FUNCS: Dict[str, Callable[..., np.ndarray]] = {
    "B0_zscore": score_b0_zscore,
    "B1_moving_average": score_b1_moving_average,
    "B2_isolation_forest": score_b2_isolation_forest,
}


def compute_baseline_scores(
    method: str,
    values: np.ndarray,
    fit_slice: slice,
) -> np.ndarray:
    """Считает score выбранного бейзлайна на всём ряду.

    Параметры:
        method: ключ B0_zscore, B1_moving_average или B2_isolation_forest.
        values: стандартизованный ряд.
        fit_slice: срез fit.
    Возвращает:
        Массив score.
    """
    # Диспетчеризация по имени — единая точка для пайплайна и отчётов.
    if method == "B0_zscore":
        return score_b0_zscore(values, fit_slice)
    if method == "B1_moving_average":
        return score_b1_moving_average(values)
    if method == "B2_isolation_forest":
        return score_b2_isolation_forest(values, fit_slice)
    raise ValueError(method)


def bb_selection_val_rows(
    values: np.ndarray,
    val_slice: slice,
    fit_slice: slice,
    seed: int = SEED,
) -> tuple[str, list[dict]]:
    """Считает AUC-PR на val с синтетической аномалией для B0–B2."""
    # Вставка на val и перебор B0–B2: лучший метод по AUC-PR на синтетике.
    val_x = values[val_slice].copy()
    val_y = np.zeros(len(val_x), dtype=np.int64)
    val_x_syn, val_y_syn = inject_reversed_anomaly(val_x, val_y, seed=seed)
    values_syn = values.copy()
    values_syn[val_slice] = val_x_syn
    # Полный ряд со вставкой: score бейзлайна на val той же длины, что в тесте.

    best_method = BASELINE_ORDER[0]
    best_pr = -1.0
    report_rows: List[dict] = []
    for method in BASELINE_ORDER:
        full_scores = compute_baseline_scores(method, values_syn, fit_slice)
        syn_scores = full_scores[val_slice]
        pr = float(average_precision_score(val_y_syn, syn_scores))
        report_rows.append({"method": method, "auc_pr_val_synthetic": pr})
        # ε и узкое окно равенства + порядок BASELINE_ORDER — без рулетки.
        if pr > best_pr + 1e-5 or (
            abs(pr - best_pr) < 0.01
            and BASELINE_ORDER.index(method)
            < BASELINE_ORDER.index(best_method)
        ):
            best_pr = pr
            best_method = method
    return best_method, report_rows


def write_bb_selection_val_report(
    report_rows: list[dict],
    selected_method: str,
    results_dir: Path | None = None,
) -> Path:
    """Сохраняет таблицу выбора BB на val с синтетической аномалией."""
    # selected_bb=1 в CSV — явная метка победителя для ноутбука и diff.
    results_dir = results_dir or RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in report_rows:
        r = dict(row)
        r["selected_bb"] = int(r.get("method") == selected_method)
        rows.append(r)
    out = results_dir / "bb_selection_val.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def record_bb_selection_val(
    values: np.ndarray,
    val_slice: slice,
    fit_slice: slice,
    active_bb: str,
    seed: int = SEED,
    results_dir: Path | None = None,
) -> Path:
    """Пишет bb_selection_val.csv для активного BB (конфиг или авто-выбор)."""
    # Пересчитываем строки, но selected_bb = active_bb из run_config.
    _, rows = bb_selection_val_rows(values, val_slice, fit_slice, seed=seed)
    return write_bb_selection_val_report(
        rows, active_bb, results_dir=results_dir
    )


def select_best_baseline(
    values: np.ndarray,
    val_slice: slice,
    fit_slice: slice,
    threshold_rule: str = "max",
    seed: int = SEED,
) -> str:
    """Выбирает BB по AUC-PR на val с синтетической аномалией."""
    # Автовыбор всегда пишет отчёт — иначе теряется след решения BB.
    best_method, rows = bb_selection_val_rows(
        values, val_slice, fit_slice, seed=seed
    )
    write_bb_selection_val_report(rows, best_method)
    return best_method


def evaluate_baseline_on_test(
    method: str,
    values: np.ndarray,
    labels: np.ndarray,
    splits: dict,
    anomaly_global: tuple[int, int],
    threshold_rule: str = "max",
) -> dict:
    """Оценивает бейзлайн на тесте с порогом по val.

    Параметры:
        method: имя бейзлайна.
        values: стандартизованный ряд.
        labels: метки ряда.
        splits: fit, val, test.
        anomaly_global: границы аномалии.
        threshold_rule: правило порога.
    Возвращает:
        Словарь метрик evaluate_scores плюс method.
    """
    # tau только с val_scores — тестовая аномалия UCR не участвует в пороге.
    scores = compute_baseline_scores(method, values, splits["fit"])
    val_s = scores[splits["val"]]
    tau = threshold_from_val(val_s, threshold_rule)
    # test_s и test_y — единый вызов evaluate_scores для сводных CSV/ноутбука.
    test_s = scores[splits["test"]]
    test_y = labels[splits["test"]]
    m = evaluate_scores(
        test_y,
        test_s,
        tau,
        anomaly_global=anomaly_global,
        test_start=splits["test"].start,
    )
    m["method"] = method
    return m
