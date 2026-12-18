#!/usr/bin/env python3
"""Сравнение adj_best_f1: референс туториала (tests) vs наш pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

from sklearn.preprocessing import StandardScaler

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from src.moment_model import load_moment_model
from src.protocol_checkpoint import pipeline_zero_shot_adj_best_f1
from src.repro import control_randomness
from src.ucr import load_ucr_series
from tests.reference_tutorial_replica import reference_adj_best_f1_on_test


def main() -> int:
    # Участок: основная логика скрипта (1).
    """Сверяет adj_best_f1 референса туториала с нашим pipeline на 198."""
    # Масштабирование ряда 198 и test с индекса 50 000.
    control_randomness(42)
    device = "cpu"
    s = load_ucr_series(uid=198)
    scaler = StandardScaler()
    scaler.fit(s.values[:50000].reshape(-1, 1))
    values = scaler.transform(s.values.reshape(-1, 1)).ravel()
    labels = s.labels
    test_sl = slice(50000, len(values))

    # Участок: основная логика скрипта (2).
    model = load_moment_model("large", False, device)
    # Пара чисел: референс туториала и наш pipeline_zero_shot.
    ref = reference_adj_best_f1_on_test(
        values[test_sl], labels[test_sl], model, device
    )
    ours = pipeline_zero_shot_adj_best_f1(
        values, labels, test_sl, model, device
    )
    print(f"reference_adj_best_f1: {ref:.6f}")
    print(f"our_pipeline_adj_best_f1: {ours:.6f}")
    print(f"|delta|: {abs(ref - ours):.12f}")
    return 0


if __name__ == "__main__":
    main()
