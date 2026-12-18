#!/usr/bin/env python3
"""Юнит-проверки окон, склейки, загрузки UCR и метрик."""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import RESULTS_DIR, SEQ_LEN  # noqa: E402
from src.metrics import metrics_self_check  # noqa: E402
from src.preprocess import fit_scaler, transform_series  # noqa: E402
from src.ucr import load_ucr_series, make_splits  # noqa: E402
from src.windows import (  # noqa: E402
    WindowDataset,
    stitch_window_predictions,
)

# Набор регрессионных проверок протокола UCR/MOMENT до полного GPU-прогона.
# Запуск из корня без PYTHONPATH: sys.path вставляется выше импортов src.

TEST_CASES = [
    "test_ucr_load_and_split",
    "test_window_coverage",
    "test_stitch_tutorial_length",
    "test_section7_selection_on_synthetic_val_scores",
    "test_upsample_repeat_non_multiple_length",
    "test_auxiliary_scores_match_test_length",
    "test_overlap_stride128_truncated_series_198",
    "test_out_txt_values_identical",
    "test_protocol_checkpoint_out_header_none_equivalence",
    "test_protocol_checkpoint_b_equivalence_dev",
    "test_grid_adj_best_f1_cached_parity",
    "test_metrics_self_check",
    "test_series_period_zero_variance",
]


def test_ucr_load_and_split() -> None:
    """Проверяет загрузку ряда 198 и split."""
    s = load_ucr_series(uid=198)
    assert len(s.values) == 128767
    splits = make_splits(s, main_series=True)
    assert splits["fit"].stop == 40000
    assert splits["val"].stop == 50000
    # В fit и val не должно быть меток аномалии (утечка в обучение).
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
    # Каждая точка test попадает хотя бы в одно окно stride 512.
    cnt = np.zeros(length, dtype=np.int64)
    for start in ds.starts:
        s_loc = int(start)
        e_loc = min(s_loc + SEQ_LEN, length)
        cnt[s_loc:e_loc] += 1
    assert np.all(cnt > 0), f"Непокрытые точки: {(cnt == 0).sum()}"


def test_stitch_tutorial_length() -> None:
    """Проверяет формулу склейки на длине теста 198."""
    length = 78767
    n_win = length // 512 + 1
    windows = np.arange(n_win * 512, dtype=np.float64).reshape(n_win, 512)
    # Инвариант туториала: ceil(test/512) окон сшиваются ровно в test_len.
    out = stitch_window_predictions(windows, length)
    assert len(out) == length


def test_section7_selection_on_synthetic_val_scores() -> None:
    """Выбор score×порог: нужен val со синтетической вставкой."""
    from src.extended_compare import (  # noqa: E402
        SCORE_KINDS,
        select_best_score_threshold_val,
    )
    from src.scores import threshold_from_val  # noqa: E402
    from sklearn.metrics import f1_score

    n = 2000
    val_y_syn = np.zeros(n, dtype=np.int64)
    val_y_syn[500:510] = 1
    kinds = [k for k in SCORE_KINDS if k != "interleaved"]
    scores_clean = {k: np.full(n, 0.5, dtype=np.float64) for k in kinds}
    scores_syn = {k: np.full(n, 0.5, dtype=np.float64) for k in kinds}
    scores_syn["se"][500:510] = 50.0
    # Селектор §7 должен поднять SE, если только у него пик на вставке.

    def best_f1(scores_map: dict) -> tuple[float, str]:
        """Лучший F1 на синтетическом val для карты score по видам."""
        kind, rule = select_best_score_threshold_val(val_y_syn, scores_map)
        s = scores_map[kind]
        # Порог только из val (max), без подглядывания в test.
        pred = (s >= threshold_from_val(s, rule)).astype(np.int64)
        return float(f1_score(val_y_syn, pred, zero_division=0)), kind

    # На плоском val без вставки F1 остаётся низким; с пиком SE — высоким.
    f1_clean, kind_clean = best_f1(scores_clean)
    f1_syn, kind_syn = best_f1(scores_syn)
    assert kind_syn == "se"
    assert f1_syn > 0.5
    assert f1_clean < 0.2
    assert f1_syn > f1_clean + 0.3


def test_upsample_repeat_non_multiple_length() -> None:
    """upsample_repeat дополняет хвост при 128767 % 10 != 0."""
    from src.section7_auxiliary import upsample_repeat  # noqa: E402

    target = 78767
    se_ds = np.arange(7876, dtype=np.float64)
    up = upsample_repeat(se_ds, 10, target)
    # Длина test 198 не кратна 10: хвост дублирует последний даунсэмпл-блок.
    assert len(up) == target
    assert up[-1] == up[78759]


def test_auxiliary_scores_match_test_length() -> None:
    """Вспомогательные преобразования score сохраняют длину test."""
    from src.section7_auxiliary import (  # noqa: E402
        _rolling_smooth,
        align_scores_to_length,
        causal_mad_normalize,
        downsample_block,
        upsample_repeat,
    )

    test_len = 78767
    test_y = np.zeros(test_len, dtype=np.int64)
    scores = np.random.default_rng(0).random(test_len)
    # Каждое преобразование auxiliary должно совпадать с len(test_y).
    assert len(_rolling_smooth(scores, 64)) == test_len
    assert len(causal_mad_normalize(scores, 512)) == test_len
    te_ds, _ = downsample_block(scores, test_y, 10)
    up = upsample_repeat(te_ds, 10, test_len)
    assert len(up) == test_len
    short = np.random.default_rng(1).random(test_len - 7)
    # Короткий discord/overlap профиль дополняется без сдвига начала test.
    aligned = align_scores_to_length(short, test_len)
    assert len(aligned) == test_len


def test_overlap_stride128_truncated_series_198() -> None:
    """E2E: overlap stride 128 на урезанном ряде 198 (длина не кратна 10)."""
    from src.moment_model import load_moment_model  # noqa: E402
    from src.pipeline_main import prepare_series_context  # noqa: E402
    from src.section7_auxiliary import (  # noqa: E402
        downsample_block,
        overlap_median_recon_scores,
        upsample_repeat,
    )

    n_total = 128765
    # Урезание на 2 точки: регрессия длины при overlap×downsample×upsample.
    ctx = prepare_series_context(198, main_series=True)
    values = ctx["values"][:n_total]
    labels = ctx["labels"][:n_total]
    test_sl = slice(ctx["splits"]["test"].start, n_total)
    test_y = labels[test_sl]
    model = load_moment_model("small", False, "cpu")
    # Stride 128 даёт больше окон; медиана по точке должна дать len=test.
    scores = overlap_median_recon_scores(
        model, values, labels, test_sl, 128, "cpu", batch_size=16
    )
    assert len(scores) == len(test_y)
    te_ds, _ = downsample_block(values[test_sl], test_y, 10)
    se_ds = np.linspace(0, 1, len(te_ds))
    se_up = upsample_repeat(se_ds, 10, len(test_y))
    assert len(se_up) == len(test_y)


def test_out_txt_values_identical() -> None:
    """Жёстко: значения .out (header=None) и UCR txt совпадают."""
    from src.protocol_checkpoint import (  # noqa: E402
        assert_out_txt_values_identical,
    )

    assert assert_out_txt_values_identical(tol=0.0) == 0.0


def test_protocol_checkpoint_out_header_none_equivalence() -> None:
    """Pipeline ≡ reference на .out header=None (|Δadj_best_f1| ≤ 1e-6)."""
    from src.moment_model import load_moment_model  # noqa: E402
    from src.protocol_checkpoint import (  # noqa: E402
        TRAIN_END_MOMENT,
        ensure_out_file,
        pipeline_zero_shot_adj_best_f1,
    )
    from tests.reference_tutorial_replica import (  # noqa: E402
        load_tutorial_out_series,
        reference_adj_best_f1_on_test,
    )

    scaled, labels = load_tutorial_out_series(ensure_out_file(), header="none")
    test_sl = slice(TRAIN_END_MOMENT, len(scaled))
    # Checkpoint A: тот же ряд, что в momentfm .out без заголовка CSV.
    model = load_moment_model("large", False, "cpu")
    ours = pipeline_zero_shot_adj_best_f1(
        scaled, labels, test_sl, model, "cpu", 32
    )
    ref = reference_adj_best_f1_on_test(
        scaled[test_sl], labels[test_sl], model, "cpu", batch_size=32
    )
    # Допуск 1e-6: float32 реконструкция, идентичность алгоритма важнее.
    assert abs(ours - ref) < 1e-6


def test_protocol_checkpoint_b_equivalence_dev() -> None:
    """Checkpoint B: наш pipeline ≡ reference replica (только dev-тест)."""
    from src.moment_model import load_moment_model  # noqa: E402
    from src.pipeline_main import prepare_series_context  # noqa: E402
    from src.protocol_checkpoint import (  # noqa: E402
        pipeline_zero_shot_adj_best_f1,
    )
    from tests.reference_tutorial_replica import (  # noqa: E402
        reference_adj_best_f1_on_test,
    )

    ctx = prepare_series_context(198, main_series=True)
    model = load_moment_model("large", False, "cpu")
    # Checkpoint B: официальный txt и сплиты эксперимента (не .out).
    sl = ctx["splits"]["test"]
    ours = pipeline_zero_shot_adj_best_f1(
        ctx["values"], ctx["labels"], sl, model, "cpu", 32
    )
    ref = reference_adj_best_f1_on_test(
        ctx["values"][sl], ctx["labels"][sl], model, "cpu"
    )
    assert abs(ours - ref) < 1e-6


def test_grid_adj_best_f1_cached_parity() -> None:
    """Кэш adjbestf1 в grid даёт те же значения."""
    from src.extended_compare import grid_extended_rows  # noqa: E402
    from src.metrics import evaluate_scores  # noqa: E402

    n = 500
    rng = np.random.default_rng(7)
    y = np.zeros(n, dtype=np.int64)
    y[200:220] = 1
    s = rng.random(n)
    val_map = test_map = {"se": s}
    # Сетка extended кэширует adj_best_f1 — сверяем с прямым evaluate_scores.

    def eval_fn(yt, sc, tau, adj_best_f1_value=None):
        """Передаёт adj_best_f1_value в evaluate_scores для grid."""
        return evaluate_scores(
            yt, sc, tau, adj_best_f1_value=adj_best_f1_value
        )

    rows = grid_extended_rows("t", val_map, test_map, y, eval_fn)
    full = evaluate_scores(y, s, tau=0.5)
    # Строка se должна совпасть с полным расчётом без кэша.
    for row in rows:
        if row["score_kind"] == "se":
            assert abs(row["adj_best_f1"] - full["adj_best_f1"]) < 1e-9


def test_metrics_self_check() -> None:
    """Самопроверка метрик momentfm."""
    # Встроенные sanity-check momentfm до тяжёлого инференса.
    checks = metrics_self_check()
    failed = [k for k, v in checks.items() if not v]
    assert not failed, f"Провалены проверки: {failed}"


def test_series_period_zero_variance() -> None:
    """estimate_period_acf при нулевой дисперсии (без деления на 0)."""
    from src.series_period import estimate_period_acf  # noqa: E402

    # Константный ряд: фолбэк period=10 без NaN в ACF.
    assert estimate_period_acf(np.zeros(100)) == 10
    assert estimate_period_acf(np.ones(50)) == 10
    x = np.random.default_rng(0).normal(size=200)
    assert 10 <= estimate_period_acf(x, 10, 80) <= 80


def main() -> int:
    """Точка входа: все тесты и unit_tests.json."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # Последовательный запуск без pytest: порядок TEST_CASES фиксирован.
    records = []
    for name in TEST_CASES:
        fn = globals()[name]
        try:
            fn()
            records.append({"name": name, "status": "passed"})
        except Exception as exc:
            # При первом падении пишем JSON, чтобы Colab видел traceback.
            records.append(
                {
                    "name": name,
                    "status": "failed",
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
            )
            with open(
                RESULTS_DIR / "unit_tests.json", "w", encoding="utf-8"
            ) as fh:
                json.dump({"tests": records}, fh, indent=2, ensure_ascii=False)
            raise
    # Успешный прогон: полный список passed в results/unit_tests.json.
    with open(RESULTS_DIR / "unit_tests.json", "w", encoding="utf-8") as fh:
        json.dump({"tests": records}, fh, indent=2, ensure_ascii=False)
    print("Все юнит-проверки пройдены")
    return 0


if __name__ == "__main__":
    sys.exit(main())
