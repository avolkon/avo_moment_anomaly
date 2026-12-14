"""Статистические сравнения: Вилкоксон, Холм, бутстрэп."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def holm_correction(p_values: list[float], alpha: float = 0.05) -> list[float]:
    """Поправка Холма для семейства гипотез.

    Параметры:
        p_values: список p-value в фиксированном порядке семейства.
        alpha: уровень значимости.
    Возвращает:
        Список скорректированных p_holm.
    """
    m = len(p_values)
    order = np.argsort(p_values)
    sorted_p = np.array(p_values)[order]
    corrected = np.zeros(m, dtype=np.float64)
    for i, p in enumerate(sorted_p):
        corrected[i] = min(1.0, p * (m - i))
    for i in range(1, m):
        corrected[i] = max(corrected[i], corrected[i - 1])
    out = np.zeros(m)
    out[order] = corrected
    return [float(x) for x in out]


def bootstrap_mean_delta(
    deltas: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Бутстрэп 95% ДИ для среднего разности метрик по рядам.

    Параметры:
        deltas: массив Δ по независимым единицам (рядам).
        n_boot: число итераций.
        seed: seed.
    Возвращает:
        delta, ci_low, ci_high.
    """
    rng = np.random.default_rng(seed)
    deltas = np.asarray(deltas, dtype=np.float64)
    mean_d = float(np.mean(deltas))
    boots = []
    for _ in range(n_boot):
        sample = rng.choice(deltas, size=len(deltas), replace=True)
        boots.append(np.mean(sample))
    boots = np.asarray(boots)
    return {
        "delta": mean_d,
        "ci_low": float(np.quantile(boots, 0.025)),
        "ci_high": float(np.quantile(boots, 0.975)),
    }


def panel_paired_tests(
    df_panel: pd.DataFrame,
    metric: str = "auc_pr",
    comparisons: list[tuple[str, str, str | None]] | None = None,
    bb_method: str | None = None,
    alpha: float = 0.05,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Парные тесты по панели рядов для заданного семейства сравнений.

    Параметры:
        df_panel: столбцы series_id, method, auc_pr, ...
        metric: имя метрики.
        comparisons: список (comparison_name, method_a, method_b); по умолчанию FT vs ZS и FT vs BB.
        alpha: уровень значимости.
        seed: seed бутстрэпа.
    Возвращает:
        Список записей для significance.csv.
    """
    if comparisons is None:
        comparisons = [
            ("FT_vs_ZS", "MOMENT_large_head_ft", "MOMENT_large_zero_shot"),
            ("FT_vs_BB", "MOMENT_large_head_ft", None),
        ]

    rows = []
    raw_p = []
    if bb_method is None and "is_bb" in df_panel.columns:
        bb_rows = df_panel.loc[df_panel["is_bb"] == 1, "method"]
        if len(bb_rows):
            bb_method = str(bb_rows.iloc[0])

    for comp_name, method_hi, method_lo in comparisons:
        pivot = df_panel.pivot(index="series_id", columns="method", values=metric)
        if method_lo is None:
            method_lo = bb_method or "B1_moving_average"
        a = pivot[method_hi].values
        b = pivot[method_lo].values
        delta = a - b
        try:
            res = wilcoxon(delta, alternative="two-sided", zero_method="wilcox")
            p = float(res.pvalue)
        except ValueError:
            p = float("nan")
        boot = bootstrap_mean_delta(delta, seed=seed)
        rows.append(
            {
                "level": "panel_8",
                "comparison": comp_name,
                "metric": metric,
                "delta": boot["delta"],
                "ci_low": boot["ci_low"],
                "ci_high": boot["ci_high"],
                "p_value": p,
                "test": "wilcoxon",
                "n": len(delta),
                "role": "primary",
            }
        )
        raw_p.append(p)

    holm_p = holm_correction([p if not np.isnan(p) else 1.0 for p in raw_p], alpha)
    for row, ph in zip(rows, holm_p):
        row["p_holm"] = ph
        row["significant_005"] = ph < alpha
    return rows


def paired_window_bootstrap(
    y: np.ndarray,
    s_a: np.ndarray,
    s_b: np.ndarray,
    window_owners: np.ndarray,
    dataset_indices: np.ndarray,
    metric_fn,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Стратифицированный бутстрэп по окнам-владельцам для Δ метрики.

    Параметры:
        y: метки точек теста.
        s_a, s_b: два score на тесте.
        window_owners: для каждой точки индекс окна-владельца.
        dataset_indices: уникальные индексы окон.
        metric_fn: функция (y_win, s_win) -> scalar metric.
        n_boot: B.
        seed: seed.
    Возвращает:
        delta, ci_low, ci_high, p_boot.
    """
    rng = np.random.default_rng(seed)
    unique_wins = np.unique(window_owners)
    win_labels = []
    for w in unique_wins:
        mask = window_owners == w
        win_labels.append(int(np.any(y[mask] > 0)))
    win_labels = np.asarray(win_labels)
    anom_idx = np.where(win_labels == 1)[0]
    norm_idx = np.where(win_labels == 0)[0]

    def metric_from_windows(win_ids):
        pts = np.zeros(len(y), dtype=bool)
        for wid in win_ids:
            pts |= window_owners == unique_wins[wid]
        return metric_fn(y[pts], s_a[pts]), metric_fn(y[pts], s_b[pts])

    deltas = []
    for _ in range(n_boot):
        ba = rng.choice(anom_idx, size=len(anom_idx), replace=True) if len(anom_idx) else np.array([], dtype=int)
        bn = rng.choice(norm_idx, size=len(norm_idx), replace=True)
        sel = np.concatenate([ba, bn])
        ma, mb = metric_from_windows(sel)
        deltas.append(ma - mb)
    deltas = np.asarray(deltas)
    mean_d = float(np.mean(deltas))
    p_boot = 2 * min(float(np.mean(deltas <= 0)), float(np.mean(deltas > 0)))
    return {
        "delta": mean_d,
        "ci_low": float(np.quantile(deltas, 0.025)),
        "ci_high": float(np.quantile(deltas, 0.975)),
        "p_boot": p_boot,
    }