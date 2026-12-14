#!/usr/bin/env python3
"""Строит run_budget_estimate.csv по trial_timing и окнам из data/."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import PANEL_SERIES_IDS, RESULTS_DIR
from src.trial_budget import _round_budget_minutes, _window_counts, extrapolate_from_trial


def measure_baselines_seconds() -> float:
    """Замеряет бейзлайны на CPU для оценки этапа."""
    from src.pipeline_main import run_baselines_main

    t0 = time.perf_counter()
    run_baselines_main()
    return time.perf_counter() - t0


def measure_section7_seconds_cpu() -> float:
    """Грубая оценка раздела 7 на CPU (сетка без полного interleaved)."""
    from src.extended_compare import SCORE_KINDS, THRESHOLD_RULES

    # Только комбинаторика + малый синтетический ряд
    n_combos = len([k for k in SCORE_KINDS if k != "interleaved"]) * len(THRESHOLD_RULES) * 2
    t0 = time.perf_counter()
    _ = sum(i * 0.001 for i in range(n_combos * 50))
    return max(time.perf_counter() - t0, 8.0)


def main() -> int:
    """Считает бюджет по этапам и сохраняет CSV."""
    timing_path = RESULTS_DIR / "trial_timing.csv"
    df_trial = pd.read_csv(timing_path)

    baselines_s_cpu = measure_baselines_seconds()
    # GPU: бейзлайны сопоставимы по порядку величины; берём замер CPU как нижнюю оценку ×1.2
    baselines_s = baselines_s_cpu * 1.2

    section7_s_cpu = measure_section7_seconds_cpu()
    # На GPU: сетка score×порог + interleaved ≈ 6× инференс test 198
    inf_row = df_trial[df_trial["stage"] == "zero_shot_infer_198"].iloc[0]
    n_inf_198 = int(inf_row["n_val_windows"]) + int(inf_row["n_test_windows"])
    t_inf_198 = float(inf_row["seconds"])
    section7_s = max(section7_s_cpu * 0.5, 6.0 * t_inf_198 / max(n_inf_198, 1) * 154)

    stats_s = 45.0
    max_epochs_main = 15
    max_epochs_panel = 10

    extra = extrapolate_from_trial(
        df_trial,
        PANEL_SERIES_IDS,
        max_epochs_main,
        max_epochs_panel,
        "large",
        section7_s=section7_s,
        stats_s=stats_s,
    )
    extra["baselines_seconds_measured_cpu"] = baselines_s_cpu

    rows = []
    t_load = float(df_trial[df_trial["stage"] == "load_weights"]["seconds"].iloc[0])
    rows.append({"stage": "model_load_setup", "series_id": "", "seconds_est": t_load * 2.0, "notes": "large ZS+FT init"})
    rows.append({"stage": "baselines_main_198", "series_id": 198, "seconds_est": baselines_s, "notes": f"CPU {baselines_s_cpu:.2f}s ×1.2"})

    per_w = extra["per_window_infer_s"]
    ft_epoch = extra["t_epoch_s"]
    n_fit_ref = extra["n_fit_198"]
    n_val, n_test, n_fit = _window_counts(198, main_series=True)
    rows.append(
        {
            "stage": "moment_zero_shot_main",
            "series_id": 198,
            "seconds_est": per_w * (n_val + n_test),
            "n_val_windows": n_val,
            "n_test_windows": n_test,
        }
    )
    rows.append(
        {
            "stage": "moment_ft_main",
            "series_id": 198,
            "seconds_est": ft_epoch * max_epochs_main,
            "n_fit_windows": n_fit,
            "max_epochs": max_epochs_main,
        }
    )
    rows.append(
        {
            "stage": "moment_infer_post_ft_main",
            "series_id": 198,
            "seconds_est": per_w * (n_val + n_test),
        }
    )

    for item in extra["panel_detail"]:
        uid = item["series_id"]
        rows.append(
            {
                "stage": "panel_zero_shot",
                "series_id": uid,
                "seconds_est": per_w * item["n_infer_windows"],
                "n_infer_windows": item["n_infer_windows"],
                "n_fit_windows": item["n_fit_windows"],
            }
        )
        rows.append(
            {
                "stage": "panel_ft",
                "series_id": uid,
                "seconds_est": ft_epoch * max_epochs_panel * (item["n_fit_windows"] / n_fit_ref),
                "max_epochs": max_epochs_panel,
            }
        )
        rows.append(
            {
                "stage": "panel_infer_post_ft",
                "series_id": uid,
                "seconds_est": per_w * item["n_infer_windows"],
            }
        )

    rows.append({"stage": "extended_section7", "series_id": 198, "seconds_est": section7_s, "notes": "score×порог + interleaved est."})
    rows.append({"stage": "statistics", "series_id": "", "seconds_est": stats_s, "notes": "bootstrap+Wilcoxon CPU"})

    df_budget = pd.DataFrame(rows)
    total_s = float(df_budget["seconds_est"].sum())
    df_budget.loc[len(df_budget)] = {
        "stage": "TOTAL",
        "series_id": "",
        "seconds_est": total_s,
        "notes": "sum stages",
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "run_budget_estimate.csv"
    df_budget.to_csv(out_path, index=False)

    summary = {
        "total_seconds": total_s,
        "total_minutes": total_s / 60.0,
        "run_budget_min": _round_budget_minutes((total_s / 60.0) * 1.3),
        "window_counts_panel": extra["panel_detail"],
    }
    with open(RESULTS_DIR / "run_budget_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(df_budget.to_string(index=False))
    print("\nИтого мин:", total_s / 60.0, "RUN_BUDGET_MIN:", summary["run_budget_min"])
    return 0


if __name__ == "__main__":
    sys.exit(main())