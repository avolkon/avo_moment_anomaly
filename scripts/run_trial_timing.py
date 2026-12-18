#!/usr/bin/env python3
"""Пробный замер времени для Colab и предложение run_config_proposed.json."""

# trial_timing.csv питает run_budget_estimate и лимит RUN_BUDGET_MIN.
# На CPU model_size=small; на GPU — large из DEFAULT_CONFIG.
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import pandas as pd
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import (
    DEFAULT_CONFIG,
    PANEL_SHORTEST_ID,
    RESULTS_DIR,
    STRIDE_FIT,
)
from src.moment_model import (
    FTConfig,
    finetune_head,
    load_moment_model,
    reconstruct_part,
)
from src.pipeline_main import prepare_series_context
from src.repro import collect_versions, control_randomness
from src.trial_budget import (
    format_proposed_for_display,
    propose_run_config,
    save_proposed_config,
)
from src.windows import WindowDataset


def main() -> int:
    """Снимает тайминги, экстраполирует бюджет и печатает таблицы в stdout."""
    # Стадии: load_weights → ZS infer 198 → 1 epoch FT → shortest panel infer.
    # Фиксированный сид, устройство и размер модели для trial.
    control_randomness(42)
    cfg = dict(DEFAULT_CONFIG)
    cfg["trial_run"] = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_size = cfg["model_size"] if device == "cuda" else "small"
    versions = collect_versions()

    # Накопление строк trial_timing по стадиям.
    rows = []
    t_load0 = time.perf_counter()
    model = load_moment_model(
        model_size=model_size, finetune=False, device=device
    )
    rows.append(
        {
            "stage": "load_weights",
            "series_id": 198,
            "seconds": time.perf_counter() - t_load0,
            "device": device,
            "model_size": model_size,
        }
    )

    # Контекст основного ряда 198 (fit/val/test и тензоры значений).
    ctx198 = prepare_series_context(198, main_series=True)
    values = ctx198["values"]
    labels = ctx198["labels"]
    splits = ctx198["splits"]

    # Zero-shot infer val+test на ряде 198.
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

    # Одна эпоха finetune головы на fit+val (198); отдельный вес finetune=True.
    model_ft = load_moment_model(
        model_size=model_size, finetune=True, device=device
    )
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

    # Короткий ряд панели: zero-shot infer test.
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

    # Сохранение CSV/meta и экстраполяция run_config_proposed.
    meta = {
        "hostname": platform.node(),
        "python": platform.python_version(),
        **versions,
    }
    pd.set_option("display.max_rows", None)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "trial_timing.csv", index=False)
    with open(
        RESULTS_DIR / "trial_timing_meta.json", "w", encoding="utf-8"
    ) as fh:
        json.dump(meta, fh, indent=2)

    # Экстраполяция бюджета и запись run_config_proposed.json.
    # Экстраполяция trial CSV → RUN_BUDGET_MIN и лимиты run_config_proposed.
    proposed = propose_run_config(df, base_config=cfg)
    proposed_path = save_proposed_config(proposed)

    # Вывод для ноутбука (без скачивания файлов)
    print("=" * 72)
    print("Пробный замер (trial_timing)")
    print("=" * 72)
    print(df.to_string(index=False))
    print()
    print("Железо и версии (trial_timing_meta)")
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    print()
    print("=" * 72)
    print(format_proposed_for_display(proposed))
    print("=" * 72)
    # Краткий JSON с ключами лимитов для сверки в Colab.
    display_keys = {
        k: proposed[k]
        for k in (
            "PANEL_SERIES",
            "panel_series_ids",
            "MAX_EPOCHS_MAIN",
            "MAX_EPOCHS_PANEL",
            "MODEL_SIZE",
            "STAGE_TIMEOUT_S",
            "RUN_BUDGET_MIN",
            "reductions_applied",
            "extrapolation_minutes_raw",
        )
        if k in proposed
    }
    print(json.dumps(display_keys, indent=2, ensure_ascii=False))
    print(f"\nСохранено: {proposed_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
