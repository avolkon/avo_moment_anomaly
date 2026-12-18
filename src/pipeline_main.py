"""Сборка прогона на основном ряде 198: бейзлайны и подготовка метрик."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.baselines import evaluate_baseline_on_test, select_best_baseline
from src.config import (
    DEFAULT_CONFIG,
    RESULTS_DIR,
    save_config,
)
from src.preprocess import fit_scaler, transform_series
from src.repro import control_randomness
from src.ucr import load_ucr_series, make_splits


def run_baselines_main(
    config: dict | None = None,
    results_path: Path | None = None,
) -> pd.DataFrame:
    """Запускает B0–B2 на основном ряде 198 и сохраняет metrics_main.csv.

    Параметры:
        config: конфигурация; по умолчанию DEFAULT_CONFIG.
        results_path: путь к CSV.
    Возвращает:
        DataFrame метрик.
    """
    # Стандартизация 198, BB на val, метрики B0–B2 на test → metrics_main.
    if config is None:
        # Приоритет сохранённого run_config из results/ над DEFAULT.
        cfg_path = RESULTS_DIR / "run_config.json"
        if cfg_path.exists():
            import json

            config = json.loads(cfg_path.read_text(encoding="utf-8"))
        else:
            config = dict(DEFAULT_CONFIG)
    else:
        config = dict(config)
    control_randomness(config["seed"])
    series = load_ucr_series(uid=198)
    splits = make_splits(series, main_series=True)
    # Scaler только по fit; val/test без утечки статистики.
    scaler = fit_scaler(series.values, splits["fit"])
    values = transform_series(series.values, scaler)

    bb = select_best_baseline(
        values,
        splits["val"],
        splits["fit"],
        threshold_rule=config["threshold_rule"],
    )
    config["best_baseline"] = bb

    rows = []
    # Три бейзлайна; флаг is_bb отмечает выбранный на val.
    for method in ["B0_zscore", "B1_moving_average", "B2_isolation_forest"]:
        t0 = time.perf_counter()
        m = evaluate_baseline_on_test(
            method,
            values,
            series.labels,
            splits,
            series.anomaly,
            threshold_rule=config["threshold_rule"],
        )
        m["runtime_s"] = time.perf_counter() - t0
        m["is_bb"] = int(method == bb)
        rows.append(m)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    path = results_path or RESULTS_DIR / "metrics_main.csv"
    df.to_csv(path, index=False)
    # Обновляем run_config.json с полем best_baseline.
    save_config(config)
    return df


def prepare_series_context(
    uid: int, main_series: bool = False
) -> dict[str, Any]:
    """Готовит стандартизованный ряд, splits и датасеты для одного uid.

    Параметры:
        uid: id ряда UCR.
        main_series: жёсткий split для 198.
    Возвращает:
        Словарь с series, values, labels, splits, scaler.
    """
    # Общий контекст для checkpoint, trial_budget и панельного прогона.
    series = load_ucr_series(uid=uid)
    splits = make_splits(series, main_series=main_series and uid == 198)
    scaler = fit_scaler(series.values, splits["fit"])
    # Стандартизованный ряд — вход для окон и MOMENT.
    values = transform_series(series.values, scaler)
    return {
        "series": series,
        "values": values,
        "labels": series.labels,
        "splits": splits,
        "scaler": scaler,
    }
