#!/usr/bin/env python3
"""Smoke-тест MOMENT: малый число окон на ряде 198 (CPU/GPU)."""

from __future__ import annotations
from src.windows import WindowDataset
from src.scores import score_from_recon, threshold_from_val
from src.repro import control_randomness, print_versions
from src.pipeline_main import prepare_series_context
from src.moment_model import load_moment_model, reconstruct_part
from src.metrics import evaluate_scores
from src.config import DEFAULT_CONFIG, RESULTS_DIR, SEQ_LEN

import json
import sys
import time

import torch

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def main() -> int:
    # Участок: основная логика скрипта (1).
    """Загружает модель, 3 окна test, считает метрики."""
    # Начало кода функции main.
    control_randomness(42)
    print_versions()
    cfg = dict(DEFAULT_CONFIG)
    model_size = (
        "small" if not torch.cuda.is_available() else cfg["model_size"]
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"model_size={model_size} device={device}")

    # Участок: основная логика скрипта (2).
    ctx = prepare_series_context(198, main_series=True)
    values = ctx["values"]
    labels = ctx["labels"]
    splits = ctx["splits"]
    series = ctx["series"]

    test_sl = splits["test"]
    test_len = test_sl.stop - test_sl.start
    # только первые 3 окна: укороченная test-часть
    short_len = min(test_len, SEQ_LEN * 3)
    short_slice = slice(test_sl.start, test_sl.start + short_len)

    # Участок: основная логика скрипта (3).
    t0 = time.perf_counter()
    try:
        model = load_moment_model(
            model_size=model_size, finetune=False, device=device
        )
    except Exception as exc:
        out = {"status": "skip", "reason": str(exc)}
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(
            RESULTS_DIR / "smoke_moment.json", "w", encoding="utf-8"
        ) as fh:
            json.dump(out, fh, indent=2)
        print(f"Smoke пропущен: {exc}")
        return 0

    load_s = time.perf_counter() - t0
    val_ds = WindowDataset(values, labels, splits["val"], stride=512)
    short_test_ds = WindowDataset(values, labels, short_slice, stride=512)

    t1 = time.perf_counter()
    val_recon = reconstruct_part(model, val_ds, batch_size=8, device=device)
    test_recon = reconstruct_part(
        model, short_test_ds, batch_size=8, device=device
    )
    infer_s = time.perf_counter() - t1

    # Участок: основная логика скрипта (4).
    val_scores = score_from_recon(values[splits["val"]], val_recon)
    test_scores = score_from_recon(values[short_slice], test_recon)
    tau = threshold_from_val(val_scores, "max")
    test_y = labels[short_slice]
    # Метрики на укороченном test с порогом val-max.
    metrics = evaluate_scores(
        test_y,
        test_scores,
        tau,
        anomaly_global=series.anomaly,
        test_start=short_slice.start,
    )

    # JSON smoke_moment.json со статусом и выборкой метрик.
    out = {
        "status": "ok",
        "model_size": model_size,
        "device": device,
        "load_s": load_s,
        "infer_s": infer_s,
        "n_val_windows": len(val_ds),
        "n_test_windows": len(short_test_ds),
        "metrics_sample": {
            k: metrics[k] for k in ("auc_pr", "adj_best_f1", "tau")
        },
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "smoke_moment.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, default=float)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
