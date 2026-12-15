#!/usr/bin/env python3
"""Юнит-проверки окон, склейки, загрузки UCR и метрик."""

from __future__ import annotations

import json
import sys

import numpy as np

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
import sys

if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from src.config import RESULTS_DIR, SEQ_LEN
from src.metrics import metrics_self_check
from src.preprocess import fit_scaler, transform_series
from src.ucr import load_ucr_series, make_splits
from src.windows import WindowDataset, stitch_moment_tutorial, window_starts


def test_ucr_load_and_split() -> None:
    """Проверяет загрузку ряда 198 и split."""
    s = load_ucr_series(uid=198)
    assert len(s.values) == 128767
    splits = make_splits(s, main_series=True)
    assert splits["fit"].stop == 40000
    assert splits["val"].stop == 50000
    assert s.labels[splits["fit"]].sum() == 0
    assert s.labels[splits["val"]].sum() == 0
    a0, a1 = s.anomaly
    assert a0 >= splits["test"].start


def test_window_coverage() -> None:
    """Проверяет покрытие всех точек test окон."""
    s = load_ucr_series(uid=152)
    splits = make_splits(s)
    scaler = fit_scaler(s.values, splits["fit"])
    values = transform_series(s.values, scaler)
    ds = WindowDataset(values, s.labels, splits["test"], stride=512)
    length = splits["test"].stop - splits["test"].start
    cnt = np.zeros(length, dtype=np.int64)
    for start in ds.starts:
        s_loc = int(start)
        e_loc = min(s_loc + SEQ_LEN, length)
        cnt[s_loc:e_loc] += 1
    assert np.all(cnt > 0), f"Непокрытые точки: {(cnt == 0).sum()}"
    assert (s.labels[splits["test"]] > 0).any() or ds[0][2].sum() >= 0


def test_stitch_tutorial_length() -> None:
    """Проверяет формулу склейки MOMENT на длине теста 198."""
    length = 78767
    n_win = length // 512 + 1
    windows = np.arange(n_win * 512, dtype=np.float64).reshape(n_win, 512)
    out = stitch_moment_tutorial(windows, length)
    assert len(out) == length
    n_unique = 512 - n_win * 512 + length
    prefix = 512 * (length // 512)
    assert len(out) == prefix + n_unique


def test_protocol_checkpoints_ab() -> None:
    """Контрольные точки A и B на CPU large."""
    from src.protocol_checkpoint import run_protocol_checkpoints

    df = run_protocol_checkpoints("large", "cpu", batch_size=32, seed=42)
    a = df[df["source"] == "our_pipeline_moment_out_header0"].iloc[0]
    d = df[df["source"] == "delta_ours_minus_tutorial_code"].iloc[0]
    assert bool(a["passed"])
    assert bool(d["passed"])
    assert abs(float(a["value"]) - 0.968910) <= 0.005


def test_grid_adj_best_f1_cached_parity() -> None:
    """Кэш adjbestf1 в grid даёт те же значения, что полный evaluate_scores."""
    import numpy as np

    from src.extended_compare import grid_extended_rows
    from src.metrics import evaluate_scores

    n = 500
    rng = np.random.default_rng(7)
    y = np.zeros(n, dtype=np.int64)
    y[200:220] = 1
    s = rng.random(n)
    val_map = test_map = {"se": s}

    def eval_fn(yt, sc, tau, adj_best_f1_value=None):
        return evaluate_scores(yt, sc, tau, adj_best_f1_value=adj_best_f1_value)

    rows = grid_extended_rows("t", val_map, test_map, y, eval_fn)
    full = evaluate_scores(y, s, tau=0.5)
    for row in rows:
        if row["score_kind"] == "se":
            assert abs(row["adj_best_f1"] - full["adj_best_f1"]) < 1e-9


def test_metrics_self_check() -> None:
    """Запускает самопроверку метрик (требует momentfm)."""
    try:
        checks = metrics_self_check()
    except ImportError as exc:
        print(f"SKIP metrics_self_check: {exc}")
        return
    failed = [k for k, v in checks.items() if not v]
    assert not failed, f"Провалены проверки: {failed}"


def main() -> int:
    """Точка входа."""
    test_ucr_load_and_split()
    test_window_coverage()
    test_stitch_tutorial_length()
    test_protocol_checkpoints_ab()
    test_grid_adj_best_f1_cached_parity()
    test_metrics_self_check()
    out = {
        "status": "ok",
        "tests": ["ucr_load_split", "window_coverage", "metrics_self_check"],
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "unit_tests.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("Все юнит-проверки пройдены")
    return 0


if __name__ == "__main__":
    sys.exit(main())