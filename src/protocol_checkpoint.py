"""Справочная таблица контрольной точки и согласованность .out / .txt."""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Literal, Union

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import PROJECT_ROOT, RESULTS_DIR, STRIDE_EVAL
from src.metrics import adjbestf1, evaluate_scores
from src.moment_model import load_moment_model, reconstruct_part
from src.pipeline_main import prepare_series_context
from src.repro import control_randomness
from src.scores import score_from_recon, threshold_from_val
from src.ucr import load_ucr_series
from src.windows import WindowDataset

TUTORIAL_CITATION = (
    "https://github.com/moment-timeseries-foundation-model/moment/blob/main/"
    "tutorials/anomaly_detection.ipynb"
)
PUBLISHED_ADJ_BEST_F1 = 0.968910

# Сверка tutorial .out, нашего pipeline и манифеста UCR txt для ряда 198.

OUT_PATH = (
    PROJECT_ROOT
    / "data/moment_tutorial/198_UCR_Anomaly_tiltAPB2_50000_124159_124985.out"
)
OUT_URL = (
    "https://github.com/moment-timeseries-foundation-model/moment/"
    "raw/main/data/198_UCR_Anomaly_tiltAPB2_50000_124159_124985.out"
)
TRAIN_END_MOMENT = 50000


def ensure_out_file() -> Path:
    """Скачивает .out туториала при отсутствии."""
    if OUT_PATH.is_file():
        return OUT_PATH
    # Ленивая загрузка эталонного .out из репозитория MOMENT.
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(OUT_URL, OUT_PATH)
    return OUT_PATH


def load_moment_out_raw(
    header: Union[Literal["none"], int] = "none",
) -> tuple[np.ndarray, np.ndarray]:
    """Читает .out: значения и метки как в файле (без масштабирования)."""
    ensure_out_file()
    # header=0 — как pandas по умолчанию; none — сырой числовой столбец.
    if header == "none":
        df = pd.read_csv(OUT_PATH, header=None)
    else:
        df = pd.read_csv(OUT_PATH, header=0)
    # Интерполяция пропусков в значениях ряда (как в туториале).
    series_col = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    series_col.interpolate(method="cubic", inplace=True)
    raw = series_col.values.astype(np.float64)
    # Метки аномалии — последний столбец, NaN → 0.
    labels = df.iloc[:, -1].fillna(0).values.astype(np.int64)
    return raw, labels


def scale_series_moment(
    raw: np.ndarray, train_end: int = TRAIN_END_MOMENT
) -> np.ndarray:
    """StandardScaler на префиксе train_end, как в туториале MOMENT."""
    scaler = StandardScaler()
    scaler.fit(raw[:train_end].reshape(-1, 1))
    return scaler.transform(raw.reshape(-1, 1)).ravel()


def anomaly_span_from_labels(labels: np.ndarray) -> tuple[int, int]:
    """Индексы начала и конца аномалии по меткам (0-based включительно)."""
    idx = np.where(labels > 0)[0]
    if len(idx) == 0:
        return -1, -1
    return int(idx[0]), int(idx[-1])


def _zs_test_metrics(
    scaled: np.ndarray,
    labels: np.ndarray,
    val_slice: slice,
    test_slice: slice,
    anomaly_global: tuple[int, int],
    model,
    device: str,
    batch_size: int,
) -> dict:
    """Метрики ZS на test с τ по val (max)."""
    # τ по SE на val (max), затем evaluate_scores на test.
    # Val и test: одинаковый ZS-модель и stride окон.
    val_recon = reconstruct_part(
        model,
        WindowDataset(scaled, labels, val_slice, STRIDE_EVAL),
        batch_size=batch_size,
        device=device,
    )
    val_scores = score_from_recon(scaled[val_slice], val_recon, "se")
    tau = threshold_from_val(val_scores, "max")

    test_recon = reconstruct_part(
        model,
        WindowDataset(scaled, labels, test_slice, STRIDE_EVAL),
        batch_size=batch_size,
        device=device,
    )
    test_scores = score_from_recon(scaled[test_slice], test_recon, "se")
    # evaluate_scores: порог τ, AUC и adj_best_f1 на test.
    return evaluate_scores(
        labels[test_slice],
        test_scores,
        tau,
        anomaly_global=anomaly_global,
        test_start=test_slice.start,
    )


def pipeline_zero_shot_adj_best_f1(
    values: np.ndarray,
    labels: np.ndarray,
    test_slice: slice,
    model,
    device: str,
    batch_size: int = 32,
) -> float:
    """Наш pipeline: WindowDataset, склейка окон, SE, adjbestf1 на test."""
    # Упрощённая строка b/c: только test, порог по adjbestf1.
    test_ds = WindowDataset(values, labels, test_slice, STRIDE_EVAL)
    recon = reconstruct_part(
        model, test_ds, batch_size=batch_size, device=device
    )
    test_x = values[test_slice]
    scores = score_from_recon(test_x, recon, kind="se")
    return float(adjbestf1(labels[test_slice], scores))


def assert_out_txt_values_identical(tol: float = 0.0) -> float:
    """Жёсткая проверка: .out (header=None) и UCR txt — те же значения."""
    raw_out, _ = load_moment_out_raw(header="none")
    txt = load_ucr_series(uid=198)
    # Побайтовое согласование значений ряда до любых checkpoint-метрик.
    diff = float(np.max(np.abs(raw_out - txt.values)))
    if diff > tol:
        raise RuntimeError(
            f".out (header=None) и txt расходятся: max|diff|={diff}, "
            f"ожидалось ≤ {tol}"
        )
    return diff


def run_protocol_checkpoints(
    model_size: str = "large",
    device: str | None = None,
    batch_size: int = 32,
    seed: int = 42,
    dry_run: bool = False,
) -> pd.DataFrame:
    """Таблица protocol_checkpoint.csv; стоп при расхождении out/txt."""
    # Строки a–d: опубликованный F1, .out с разным header, наш split по txt.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if dry_run:
        # Минимальный csv без загрузки MOMENT (smoke ноутбука).
        df = pd.DataFrame([{"row_id": "dry_run", "source": "skipped"}])
        df.to_csv(RESULTS_DIR / "protocol_checkpoint.csv", index=False)
        return df

    control_randomness(seed)
    if device is None:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Жёсткий стоп: расхождение .out и txt недопустимо для строки c/d.
    max_diff = assert_out_txt_values_identical(tol=0.0)
    # Одна ZS large на все строки таблицы (b, c, d).
    model = load_moment_model(model_size, finetune=False, device=device)
    ctx = prepare_series_context(198, main_series=True)
    # Val для строк b/c берём из split txt (не из хвоста .out).
    val_sl = ctx["splits"]["val"]

    # Строка a — эталон из ноутбука, без пересчёта моделью.
    rows: list[dict] = [
        {
            "row_id": "a_published",
            "source": "tutorial_anomaly_detection.ipynb",
            "adj_best_f1": PUBLISHED_ADJ_BEST_F1,
            "auc_pr": np.nan,
            "auc_roc": np.nan,
            "n_points": 128767,
            "n_anomaly": 826,
            "anomaly_start": 124159,
            "anomaly_end": 124984,
            "train_end": TRAIN_END_MOMENT,
            "detail": f"citation={TUTORIAL_CITATION}",
            "max_abs_diff_out_txt": np.nan,
        }
    ]

    # Строки b и c: масштабирование .out train_end=50000, test — хвост.
    for row_id, header in (
        ("b_out_header0", 0),
        ("c_out_header_none", "none"),
    ):
        raw, labels = load_moment_out_raw(
            header=header
        )  # type: ignore[arg-type]
        scaled = scale_series_moment(raw)
        test_sl = slice(TRAIN_END_MOMENT, len(scaled))
        # Границы аномалии из меток файла (0-based).
        a0, a1 = anomaly_span_from_labels(labels)
        m = _zs_test_metrics(
            scaled,
            labels,
            val_sl,
            test_sl,
            (a0, a1),
            model,
            device,
            batch_size,
        )
        # Метрики test после scaler на train_end=50000.
        rows.append(
            {
                "row_id": row_id,
                "source": f"moment_out_header={header}",
                "adj_best_f1": m["adj_best_f1"],
                "auc_pr": m["auc_pr"],
                "auc_roc": m["auc_roc"],
                "n_points": len(raw),
                "n_anomaly": int(labels.sum()),
                "anomaly_start": a0,
                "anomaly_end": a1,
                "train_end": TRAIN_END_MOMENT,
                "detail": "our_pipeline_ZS_large_SE",
                "max_abs_diff_out_txt": (
                    max_diff if row_id == "c_out_header_none" else np.nan
                ),
            }
        )

    # Строка d: наш UCR txt, split сдачи и тот же ZS-протокол.
    series = ctx["series"]
    values, labels, splits = ctx["values"], ctx["labels"], ctx["splits"]
    test_sl = splits["test"]
    m = _zs_test_metrics(
        values,
        labels,
        splits["val"],
        test_sl,
        series.anomaly,
        model,
        device,
        batch_size,
    )
    a0, a1 = series.anomaly
    rows.append(
        {
            "row_id": "d_ucr_txt_827",
            "source": "ucr_txt_manifest",
            "adj_best_f1": m["adj_best_f1"],
            "auc_pr": m["auc_pr"],
            "auc_roc": m["auc_roc"],
            "n_points": len(series.values),
            "n_anomaly": int(series.labels.sum()),
            "anomaly_start": a0,
            "anomaly_end": a1,
            "train_end": series.train_end,
            "detail": "our_pipeline_ZS_large_SE_split_сдачи",
            "max_abs_diff_out_txt": max_diff,
        }
    )

    df = pd.DataFrame(rows)
    # Справочная таблица для сравнения с опубликованным adj_best_f1.
    df.to_csv(RESULTS_DIR / "protocol_checkpoint.csv", index=False)
    return df
