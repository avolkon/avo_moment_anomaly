#!/usr/bin/env python3
"""Сравнение .out (туториал) и txt: reference replica vs наш pipeline."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from src.moment_model import load_moment_model
from src.protocol_checkpoint import (
    TRAIN_END_MOMENT,
    ensure_out_file,
    pipeline_zero_shot_adj_best_f1,
)
from src.pipeline_main import prepare_series_context
from src.repro import control_randomness
from tests.reference_tutorial_replica import reference_adj_best_f1_on_test

OUT_PATH = (
    _ROOT
    / "data/moment_tutorial/198_UCR_Anomaly_tiltAPB2_50000_124159_124985.out"
)
RESULTS_CSV = _ROOT / "results/compare_out_vs_txt.csv"


@dataclass
class DatasetPrep:
    """Подготовленный ряд: масштаб, метки и срез теста для сравнения."""

    source: str
    values_full_scaled: np.ndarray
    labels_full: np.ndarray
    test_slice: slice
    n_rows_full: int


def prep_moment_out_header0() -> DatasetPrep:
    # Участок: логический блок (1).
    """Читает tutorial .out как pd.read_csv с header=0 (как momentfm)."""
    # Интерполяция пропусков и StandardScaler по train-префиксу momentfm.
    ensure_out_file()
    df = pd.read_csv(OUT_PATH)
    df.interpolate(inplace=True, method="cubic")
    labels = df.iloc[:, -1].values.astype(np.int64)
    # Колонка значений и обучение скейлера до TRAIN_END_MOMENT.
    raw = df.iloc[:, 0].values.astype(np.float64)
    scaler = StandardScaler()
    scaler.fit(raw[:TRAIN_END_MOMENT].reshape(-1, 1))
    # Полный ряд в масштабе, обученном до TRAIN_END_MOMENT.
    scaled = scaler.transform(raw.reshape(-1, 1)).ravel()
    return DatasetPrep(
        "moment_out_read_csv_header0",
        scaled,
        labels,
        slice(TRAIN_END_MOMENT, len(scaled)),
        len(df),
    )


def prep_ucr_txt_experiment() -> DatasetPrep:
    # Участок: логический блок (1).
    """Берёт ряд 198 из официального UCR txt и протокольных сплитов."""
    # Начало кода функции prep_ucr_txt_experiment.
    ctx = prepare_series_context(198, main_series=True)
    return DatasetPrep(
        "ucr_txt_experiment_split",
        ctx["values"],
        ctx["labels"],
        ctx["splits"]["test"],
        len(ctx["values"]),
    )


def main() -> int:
    # Участок: основная логика скрипта (1).
    """Сравнивает reference replica и наш pipeline для двух источников."""
    # Фиксированный сид и одна модель large на CPU.
    control_randomness(42)
    device = "cpu"
    model = load_moment_model("large", False, device)
    rows = []
    # Два источника: сдвинутый .out и корректный экспериментальный txt.
    for prep in (prep_moment_out_header0(), prep_ucr_txt_experiment()):
        tv = prep.values_full_scaled[prep.test_slice]
        tl = prep.labels_full[prep.test_slice]
        ref = reference_adj_best_f1_on_test(tv, tl, model, device)
        # Наш zero-shot pipeline на том же test-срезе.
        ours = pipeline_zero_shot_adj_best_f1(
            prep.values_full_scaled,
            prep.labels_full,
            prep.test_slice,
            model,
            device,
        )
        rows.append(
            {
                "source": prep.source,
                "reference_replica_adj_best_f1": ref,
                "our_pipeline_adj_best_f1": ours,
                "delta": ours - ref,
                "n_rows_full": prep.n_rows_full,
                "n_test": len(tv),
            }
        )
    pd.DataFrame(rows).to_csv(RESULTS_CSV, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    main()
