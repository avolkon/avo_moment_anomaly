#!/usr/bin/env python3
"""Оценка времени полного pipeline_full (все этапы, кэш моделей)."""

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
from src.trial_budget import _round_budget_minutes, _window_counts


def measure_baselines_seconds() -> float:
    from src.pipeline_main import run_baselines_main

    t0 = time.perf_counter()
    run_baselines_main()
    return time.perf_counter() - t0


def main() -> int:
    df_trial = pd.read_csv(RESULTS_DIR / "trial_timing.csv")
    t_load = float(df_trial.loc[df_trial["stage"] == "load_weights", "seconds"].iloc[0])
    t_inf198 = float(df_trial.loc[df_trial["stage"] == "zero_shot_infer_198", "seconds"].iloc[0])
    n_inf198 = int(df_trial.loc[df_trial["stage"] == "zero_shot_infer_198", "n_val_windows"].iloc[0]) + int(
        df_trial.loc[df_trial["stage"] == "zero_shot_infer_198", "n_test_windows"].iloc[0]
    )
    t_epoch_train = float(df_trial.loc[df_trial["stage"] == "finetune_1_epoch_198", "seconds"].iloc[0])
    n_fit_ref = int(df_trial.loc[df_trial["stage"] == "finetune_1_epoch_198", "n_fit_windows"].iloc[0])

    per_window_infer = t_inf198 / max(n_inf198, 1)
    baselines_s = measure_baselines_seconds() * 1.2
    stats_s = 45.0

    max_epochs_main = 15
    max_epochs_panel = 10

    rows: list[dict] = []
    rows.append(
        {
            "stage": "moment_model_cache_init",
            "seconds_est": t_load * 2,
            "notes": "2× from_pretrained (ZS+FT), далее reset_state_dict",
        }
    )
    rows.append({"stage": "baselines_main", "seconds_est": baselines_s})

    n_val, n_test, n_fit_main = _window_counts(198, main_series=True)
    t_val_epoch = per_window_infer * n_val
    rows.append({"stage": "moment_zs_main", "seconds_est": per_window_infer * (n_val + n_test)})
    rows.append(
        {
            "stage": "moment_ft_main",
            "seconds_est": max_epochs_main * (t_epoch_train + t_val_epoch),
            "notes": f"train {t_epoch_train:.2f}s + val recon {t_val_epoch:.2f}s за эпоху",
        }
    )
    rows.append({"stage": "moment_infer_post_ft_main", "seconds_est": per_window_infer * (n_val + n_test)})

    panel_total = 0.0
    for uid in PANEL_SERIES_IDS:
        nv, nt, nf = _window_counts(uid, main_series=False)
        n_inf = nv + nt
        t_train_ep = t_epoch_train * (nf / n_fit_ref)
        t_ep = t_train_ep + per_window_infer * nv
        block = per_window_infer * n_inf + max_epochs_panel * t_ep + per_window_infer * n_inf
        panel_total += block
        rows.append({"stage": f"panel_series_{uid}", "seconds_est": block, "n_fit": nf, "n_infer": n_inf})

    rows.append({"stage": "panel_8_total", "seconds_est": panel_total})
    section7_s = 4 * per_window_infer * n_test + 30.0
    rows.append({"stage": "extended_section7", "seconds_est": section7_s, "notes": "4× recon test + grid CPU"})
    rows.append({"stage": "statistics", "seconds_est": stats_s})

    df = pd.DataFrame(rows)
    total_s = float(
        sum(
            r["seconds_est"]
            for r in rows
            if r["stage"] not in ("panel_8_total",)
        )
    )
    df.loc[len(df)] = {"stage": "TOTAL", "seconds_est": total_s}
    df.to_csv(RESULTS_DIR / "run_budget_estimate.csv", index=False)
    summary = {
        "total_seconds": total_s,
        "total_minutes": total_s / 60.0,
        "run_budget_min": _round_budget_minutes((total_s / 60.0) * 1.3),
    }
    (RESULTS_DIR / "run_budget_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(df.to_string(index=False))
    print("Итого мин:", summary["total_minutes"], "RUN_BUDGET_MIN:", summary["run_budget_min"])
    return 0


if __name__ == "__main__":
    sys.exit(main())