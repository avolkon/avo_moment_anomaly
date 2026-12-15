#!/usr/bin/env python3
"""Контрольная точка zero-shot adj_best_f1 на test 198 (туториал vs наш протокол)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sklearn.preprocessing import StandardScaler

from src.metrics import evaluate_scores
from src.moment_model import moment_scores_for_splits, load_moment_model, MomentModelCache
from src.pipeline_main import prepare_series_context
from src.repro import control_randomness


def run_checkpoint(model_size: str, tutorial_scaler: bool, device: str) -> float:
    """Считает adj_best_f1 zero-shot на тесте 198."""
    control_randomness(42)
    ctx = prepare_series_context(198, main_series=True)
    series = ctx["series"]
    values = ctx["values"]
    labels = ctx["labels"]
    splits = ctx["splits"]

    if tutorial_scaler:
        scaler = StandardScaler()
        scaler.fit(series.values[: series.train_end].reshape(-1, 1))
        values = scaler.transform(series.values.reshape(-1, 1)).ravel().astype(np.float64)

    cache = MomentModelCache(model_size, device)
    model = cache.reset_zero_shot()
    _, test_scores, _ = moment_scores_for_splits(
        model,
        values,
        labels,
        splits,
        128,
        512,
        batch_size=32,
        device=device,
    )
    test_y = labels[splits["test"]]
    m = evaluate_scores(test_y, test_scores, tau=0.0, anomaly_global=series.anomaly, test_start=splits["test"].start)
    return float(m["adj_best_f1"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-size", default="large")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    ours = run_checkpoint(args.model_size, tutorial_scaler=False, device=args.device)
    tut = run_checkpoint(args.model_size, tutorial_scaler=True, device=args.device)
    print(f"adj_best_f1 наш протокол (scaler fit 0-40k, склейка туториала): {ours:.4f}")
    print(f"adj_best_f1 scaler как в туториале (0-50k train_end): {tut:.4f}")
    print("ориентир туториала: 0.9689, порог пайплайна: 0.939")
    return 0


if __name__ == "__main__":
    sys.exit(main())