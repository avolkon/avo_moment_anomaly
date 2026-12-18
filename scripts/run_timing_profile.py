#!/usr/bin/env python3
"""Профиль времени операций (CPU, small, 2 эпохи) для 198 и 182."""

from __future__ import annotations

import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from src.config import RESULTS_DIR, STRIDE_EVAL, STRIDE_FIT
from src.extended_compare import build_score_variants, grid_extended_rows
from src.metrics import evaluate_scores
from src.moment_model import (
    FTConfig,
    MomentModelCache,
    finetune_head,
    reconstruct_part,
)
from src.pipeline_main import prepare_series_context
from src.repro import control_randomness
from src.scores import threshold_from_val
from src.timing import flush_append, reset, set_context, timed
from src.windows import WindowDataset


def profile_series(
    uid: int, main: bool, epochs: int, device: str = "cpu"
) -> None:
    """Профилирует ключевые операции одного ряда."""
    set_context(f"profile_{uid}", uid)

    with timed("prepare_series_context"):
        ctx = prepare_series_context(uid, main_series=main)
    values, labels, splits, series = (
        ctx["values"],
        ctx["labels"],
        ctx["splits"],
        ctx["series"],
    )

    # Окна val/test/fit для инференса и finetune.
    vds = WindowDataset(values, labels, splits["val"], STRIDE_EVAL)
    tds = WindowDataset(values, labels, splits["test"], STRIDE_EVAL)
    test_y = labels[splits["test"]]
    train_ds = WindowDataset(values, labels, splits["fit"], STRIDE_FIT)

    # Zero-shot: кэш модели, инференс val/test, метрики на тесте.
    with timed("moment_model_cache_init"):
        cache = MomentModelCache("small", device)
    with timed("moment_reset_zero_shot"):
        model_zs = cache.reset_zero_shot()
    with timed("infer_val", n_windows=len(vds)):
        val_r = reconstruct_part(model_zs, vds, 32, device=device)
    with timed("infer_test", n_windows=len(tds)):
        test_r = reconstruct_part(model_zs, tds, 32, device=device)

    # Порог val-max и метрики на test (MSE как score).
    tau = threshold_from_val((values[splits["val"]] - val_r) ** 2, "max")
    test_scores = (values[splits["test"]] - test_r) ** 2
    with timed("metric_evaluate_scores_full", n_test_points=len(test_y)):
        evaluate_scores(
            test_y, test_scores, tau, series.anomaly, splits["test"].start
        )

    # Fine-tune головы и сетка extended для оценки времени section7.
    with timed("moment_reset_for_finetune"):
        model_ft = cache.reset_for_finetune()
    # Замер одной серии эпох finetune на fit+val.
    with timed(
        "finetune_head",
        max_epochs=epochs,
        n_fit_windows=len(train_ds),
    ):
        finetune_head(
            model_ft,
            train_ds,
            vds,
            values,
            splits["val"],
            FTConfig(max_epochs=epochs, batch_size=16, patience=99),
            device=device,
        )

    # Локальная обёртка метрик для grid_extended_rows.
    def eval_fn(y, s, tau, adj_best_f1_value=None):
        """Обёртка evaluate_scores с глобальной аномалией ряда."""
        # series.anomaly и test_start замыкаются из profile_series для сетки.
        return evaluate_scores(
            y,
            s,
            tau,
            anomaly_global=series.anomaly,
            test_start=splits["test"].start,
            adj_best_f1_value=adj_best_f1_value,
        )

    # Сетка score×порог (ZS) как в разделе 7.
    with timed("section7_grid_extended", n_test_points=len(test_y)):
        grid_extended_rows(
            "ZS",
            build_score_variants(values[splits["val"]], val_r),
            build_score_variants(values[splits["test"]], test_r),
            test_y,
            eval_fn,
        )


def main() -> int:
    """Профилирует 198 и 182, пишет timing_profile_summary.csv."""
    # Подготовка results/ и таймера wall-clock.
    control_randomness(42)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    reset(clear=True)
    t0 = time.perf_counter()
    # Основной ряд и один ряд панели при 2 эпохах FT.
    profile_series(198, True, epochs=2)
    profile_series(182, False, epochs=2)
    ops_path = RESULTS_DIR / "full_run_timing_ops.csv"
    if ops_path.exists():
        ops_path.unlink()
    flush_append(ops_path)
    import pandas as pd

    # Агрегация по operation и сводный CSV для run_budget_estimate.
    df = pd.read_csv(ops_path)
    df.to_csv(RESULTS_DIR / "full_run_timing.csv", index=False)
    agg = df.groupby("operation", as_index=False)["seconds"].sum()
    agg.to_csv(RESULTS_DIR / "timing_profile_summary.csv", index=False)
    print(agg.sort_values("seconds", ascending=False).to_string(index=False))
    print("wall_s", time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
