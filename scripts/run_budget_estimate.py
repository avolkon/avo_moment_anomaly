#!/usr/bin/env python3
"""Смета полного прогона: trial T4 (GPU) и profile CPU (metrics)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import PANEL_SERIES_IDS, RESULTS_DIR  # noqa: E402
from src.trial_budget import (  # noqa: E402
    _round_budget_minutes,
    _window_counts,
)


def measure_baselines_seconds() -> float:
    """Замеряет wall-time полного прогона бейзлайнов на CPU."""
    import time
    from src.pipeline_main import run_baselines_main

    t0 = time.perf_counter()
    run_baselines_main()
    return time.perf_counter() - t0


def _measure_interleaved_seconds_cpu() -> float:
    """Замер interleaved на val 198 (small, CPU)."""
    # Один прогон interleaved на val-окнах; масштаб ×8 для GPU в смете §7.
    import time

    from src.moment_model import load_moment_model
    from src.moment_interleaved import interleaved_scores_part
    from src.pipeline_main import prepare_series_context
    from src.windows import WindowDataset
    from src.config import STRIDE_EVAL

    ctx = prepare_series_context(198, main_series=True)
    model = load_moment_model("small", False, "cpu")
    ds = WindowDataset(
        ctx["values"], ctx["labels"], ctx["splits"]["val"], STRIDE_EVAL
    )
    t0 = time.perf_counter()
    interleaved_scores_part(model, ds, batch_size=16, device="cpu")
    return time.perf_counter() - t0


def per_point_adj_s() -> float:
    """Секунд adjbestf1 на точку теста (CPU large, momentfm)."""
    return 0.65 / 78767


def main() -> int:
    """Строит CSV/JSON сметы времени полного GPU-прогона из trial и профиля."""
    # trial_timing.csv: load, ZS infer 198 и одна эпоха FT — масштаб GPU.
    df_trial = pd.read_csv(RESULTS_DIR / "trial_timing.csv")
    t_load = float(
        df_trial.loc[df_trial["stage"] == "load_weights", "seconds"].iloc[0]
    )
    # Доля секунд на ZS infer 198 и число val+test окон для per-window GPU.
    stage_zs = df_trial["stage"] == "zero_shot_infer_198"
    t_inf198 = float(df_trial.loc[stage_zs, "seconds"].iloc[0])
    n_inf198 = int(df_trial.loc[stage_zs, "n_val_windows"].iloc[0]) + int(
        df_trial.loc[stage_zs, "n_test_windows"].iloc[0]
    )
    stage_ft = df_trial["stage"] == "finetune_1_epoch_198"
    t_epoch_trial = float(df_trial.loc[stage_ft, "seconds"].iloc[0])
    # Colab #4: ~63 s/эпоху на large (trial ~25.5 s — занижение).
    t_epoch_gpu = max(t_epoch_trial, 63.0)
    per_window_infer_gpu = t_inf198 / max(n_inf198, 1)
    per_window_val_recon_gpu = per_window_infer_gpu

    # CPU-метрики adjbestf1 и замер бейзлайнов с запасом 20 %.
    adj_per_point = per_point_adj_s()
    baselines_s = measure_baselines_seconds() * 1.2
    stats_s = 45.0
    max_epochs_main = 15
    max_epochs_panel = 10

    rows: list[dict] = []
    # Живой CPU-замер interleaved и экстраполяция на GPU для extended §7.
    interleaved_cpu = _measure_interleaved_seconds_cpu()
    interleaved_gpu = interleaved_cpu * 8.0
    protocol_s = t_load + 2 * per_window_infer_gpu * 154

    # Линейная оценка CPU времени adjbestf1 по числу test-точек и методов.
    def metrics_block(n_test_points: int, n_methods: int = 3) -> float:
        """Оценка CPU-времени adj_best_f1 на всех точках теста."""
        return adj_per_point * n_test_points * n_methods

    # Стадии протокола, кэш модели и бейзлайны в таблице сметы.
    rows.append(
        {
            "stage": "protocol_checkpoint_ab",
            "operation": "zs_infer_out_and_txt",
            "seconds_est": protocol_s,
            "notes": "load + 2× test-198 infer large",
        }
    )
    rows.append(
        {
            "stage": "moment_model_cache_init",
            "operation": "moment_model_cache_init",
            "seconds_est": t_load * 2,
        }
    )
    rows.append(
        {
            "stage": "baselines_main",
            "operation": "baselines",
            "seconds_est": baselines_s,
        }
    )

    # Ряд 198: zero-shot, FT (15 эпох), post-FT infer и метрики на test.
    n_val, n_test, n_fit_main = _window_counts(198, main_series=True)
    rows.append(
        {
            "stage": "moment_zs_main",
            "operation": "infer_val_test",
            "seconds_est": per_window_infer_gpu * (n_val + n_test),
        }
    )
    rows.append(
        {
            "stage": "moment_zs_main",
            "operation": "metrics",
            "seconds_est": metrics_block(n_test, 1),
        }
    )
    epoch_gpu = t_epoch_gpu + per_window_val_recon_gpu * n_val
    # Стоимость эпохи FT = train-step + recon всех val-окон в конце эпохи.
    rows.append(
        {
            "stage": "moment_ft_main",
            "operation": "finetune_epochs_train_valrecon",
            "seconds_est": max_epochs_main * epoch_gpu,
            "notes": f"{epoch_gpu:.2f}s/epoch GPU trial-scaled",
        }
    )
    rows.append(
        {
            "stage": "moment_infer_post_ft_main",
            "operation": "infer_val_test",
            "seconds_est": per_window_infer_gpu * (n_val + n_test),
        }
    )
    rows.append(
        {
            "stage": "moment_infer_post_ft_main",
            "operation": "metrics",
            "seconds_est": metrics_block(n_test, 1),
        }
    )

    panel_total = 0.0
    # Суммируем восемь рядов панели (отдельная строка panel_{uid}).
    for uid in PANEL_SERIES_IDS:
        nv, nt, nf = _window_counts(uid, main_series=False)
        from src.ucr import load_ucr_series

        # На панели: 2× infer, FT 10 эпох и adjbestf1 по трём методам.
        s = load_ucr_series(uid=uid)
        n_test_pts = len(s.values) - s.train_end
        series_s = (
            per_window_infer_gpu * (nv + nt) * 2
            + max_epochs_panel * (t_epoch_gpu + per_window_val_recon_gpu * nv)
            + metrics_block(n_test_pts, 3)
        )
        panel_total += series_s
        # Одна строка сметы на ряд панели (nf — число fit-окон).
        rows.append(
            {
                "stage": f"panel_{uid}",
                "operation": "panel_series_total",
                "seconds_est": series_s,
                "n_fit": nf,
            }
        )

    # Раздел 7: recon, interleaved×4, extended-метрики и статистика.
    rows.append(
        {
            "stage": "panel_total",
            "operation": "panel_8",
            "seconds_est": panel_total,
        }
    )
    # Extended: recon, interleaved×4, вспомогательные метрики и фикс. overhead.
    section7_s = (
        4 * per_window_infer_gpu * n_test
        + 2 * interleaved_gpu * 2
        + metrics_block(n_test, 2) * 4
        + 30.0
    )
    rows.append(
        {
            "stage": "extended_section7",
            "operation": "recon_plus_metrics_interleaved",
            "seconds_est": section7_s,
            "notes": (
                f"interleaved_gpu~{interleaved_gpu:.1f}s×4 " "passes×2 methods"
            ),
        }
    )
    rows.append(
        {
            "stage": "statistics_auxiliary",
            "operation": "series_198_loo_significance",
            "seconds_est": 90.0,
        }
    )
    rows.append(
        {
            "stage": "section7_auxiliary",
            "operation": "working_point_extended_variants",
            "seconds_est": 330.0,
            "notes": ("overlap128 ZS+FT, discord×9, downsample ref, VUS CPU"),
        }
    )
    rows.append(
        {
            "stage": "statistics",
            "operation": "wilcoxon_bootstrap",
            "seconds_est": stats_s,
        }
    )

    # sum(seconds_est) без panel_total; CSV и run_budget_summary.json.
    df = pd.DataFrame(rows)
    total_s = float(
        df[~df["stage"].isin(["panel_total"])]["seconds_est"].sum()
    )
    # Строка TOTAL и запись артефактов в results/.
    df.loc[len(df)] = {
        "stage": "TOTAL",
        "operation": "sum",
        "seconds_est": total_s,
    }
    df.to_csv(RESULTS_DIR / "run_budget_estimate.csv", index=False)
    # Поля summary совпадают с тем, что читает ноутбук и run_manifest.
    summary = {
        "estimate_seconds": total_s,
        "estimate_minutes": total_s / 60.0,
        "total_seconds": total_s,
        "total_minutes": total_s / 60.0,
        "run_budget_min": _round_budget_minutes((total_s / 60.0) * 1.3),
        "gpu_epoch_main_s": epoch_gpu,
        "gpu_epoch_colab_calibrated_s": t_epoch_gpu,
        "gpu_per_window_infer_s": per_window_infer_gpu,
        "cpu_adjbestf1_per_test_point_s": adj_per_point,
        "notes": (
            "GPU: infer+train из trial T4; metrics ~CPU adjbestf1×n_test; "
            "панель масштабируется по fit windows и длине test."
        ),
    }
    # JSON-сводка для run_manifest и ноутбука (estimate + RUN_BUDGET_MIN).
    (RESULTS_DIR / "run_budget_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(df.to_string(index=False))
    # Округлённый лимит минут для STAGE_TIMEOUT и Colab run-all.
    print("RUN_BUDGET_MIN", summary["run_budget_min"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
