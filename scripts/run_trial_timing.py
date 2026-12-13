#!/usr/bin/env python3
"""Пробный замер времени для Colab: ряд 198 + короткий ряд 152."""

from __future__ import annotations

import json
import platform
import sys
import time

import pandas as pd
import torch

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from src.config import DEFAULT_CONFIG, PANEL_SHORTEST_ID, RESULTS_DIR, STRIDE_FIT
from src.moment_model import FTConfig, finetune_head, load_moment_model, reconstruct_part
from src.pipeline_main import prepare_series_context
from src.repro import collect_versions, control_randomness
from src.windows import WindowDataset


def main() -> int:
    """Снимает тайминги без расчёта итоговых метрик качества."""
    control_randomness(42)
    cfg = dict(DEFAULT_CONFIG)
    cfg["trial_run"] = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_size = cfg["model_size"] if device == "cuda" else "small"
    versions = collect_versions()

    rows = []
    t_load0 = time.perf_counter()
    model = load_moment_model(model_size=model_size, finetune=False, device=device)
    rows.append(
        {
            "stage": "load_weights",
            "series_id": 198,
            "seconds": time.perf_counter() - t_load0,
            "device": device,
            "model_size": model_size,
        }
    )

    ctx198 = prepare_series_context(198, main_series=True)
    values = ctx198["values"]
    labels = ctx198["labels"]
    splits = ctx198["splits"]

    val_ds = WindowDataset(values, labels, splits["val"], stride=512)
    test_ds = WindowDataset(values, labels, splits["test"], stride=512)
    t_inf0 = time.perf_counter()
    reconstruct_part(model, val_ds, batch_size=32, device=device)
    reconstruct_part(model, test_ds, batch_size=32, device=device)
    rows.append(
        {
            "stage": "zero_shot_infer_198",
            "series_id": 198,
            "seconds": time.perf_counter() - t_inf0,
            "n_val_windows": len(val_ds),
            "n_test_windows": len(test_ds),
        }
    )

    model_ft = load_moment_model(model_size=model_size, finetune=True, device=device)
    train_ds = WindowDataset(values, labels, splits["fit"], stride=STRIDE_FIT)
    t_ft0 = time.perf_counter()
    finetune_head(
        model_ft,
        train_ds,
        val_ds,
        values,
        splits["val"],
        FTConfig(max_epochs=1, batch_size=cfg["finetune_batch_size"]),
        device=device,
    )
    rows.append(
        {
            "stage": "finetune_1_epoch_198",
            "series_id": 198,
            "seconds": time.perf_counter() - t_ft0,
            "n_fit_windows": len(train_ds),
        }
    )

    ctx152 = prepare_series_context(PANEL_SHORTEST_ID, main_series=False)
    v152 = ctx152["values"]
    lab152 = ctx152["labels"]
    sp152 = ctx152["splits"]
    test152 = WindowDataset(v152, lab152, sp152["test"], stride=512)
    t152 = time.perf_counter()
    reconstruct_part(model, test152, batch_size=32, device=device)
    rows.append(
        {
            "stage": "zero_shot_infer_shortest_panel",
            "series_id": PANEL_SHORTEST_ID,
            "seconds": time.perf_counter() - t152,
            "n_test_windows": len(test152),
        }
    )

    meta = {
        "hostname": platform.node(),
        "python": platform.python_version(),
        **versions,
    }
    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "trial_timing.csv", index=False)
    with open(RESULTS_DIR / "trial_timing_meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(df)
    print("meta:", json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())