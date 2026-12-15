"""Контрольная точка A в начале полного прогона (только наш pipeline)."""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import PROJECT_ROOT, RESULTS_DIR, STRIDE_EVAL
from src.metrics import adjbestf1
from src.moment_model import load_moment_model, reconstruct_part
from src.pipeline_main import prepare_series_context
from src.repro import control_randomness
from src.scores import score_from_recon
from src.windows import WindowDataset

# Опубликованный ориентир zero-shot adjusted best F1 (tiltAPB2, tutorial notebook):
# https://github.com/moment-timeseries-foundation-model/moment/blob/main/tutorials/anomaly_detection.ipynb
CHECK_A_REFERENCE = 0.968910
CHECK_A_TOLERANCE = 0.005
# Информационно: ожидаемое значение нашего pipeline на UCR txt (split сдачи), run #5–#6.
INFO_TXT_REFERENCE = 0.921957

OUT_PATH = (
    PROJECT_ROOT
    / "data/moment_tutorial/198_UCR_Anomaly_tiltAPB2_50000_124159_124985.out"
)
OUT_URL = (
    "https://github.com/moment-timeseries-foundation-model/moment/raw/main/data/"
    "198_UCR_Anomaly_tiltAPB2_50000_124159_124985.out"
)
TRAIN_END_MOMENT = 50000


def ensure_out_file() -> Path:
    """Скачивает .out туториала при отсутствии."""
    if OUT_PATH.is_file():
        return OUT_PATH
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(OUT_URL, OUT_PATH)
    return OUT_PATH


def load_series_moment_out_header0() -> tuple[np.ndarray, np.ndarray]:
    """Scaled ряд и метки: загрузка как AnomalyDetectionDataset (read_csv header=0)."""
    ensure_out_file()
    df = pd.read_csv(OUT_PATH)
    df.interpolate(inplace=True, method="cubic")
    labels = df.iloc[:, -1].values.astype(np.int64)
    raw = df.iloc[:, 0].values.astype(np.float64)
    scaler = StandardScaler()
    scaler.fit(raw[:TRAIN_END_MOMENT].reshape(-1, 1))
    scaled = scaler.transform(raw.reshape(-1, 1)).ravel()
    return scaled, labels


def pipeline_zero_shot_adj_best_f1(
    values: np.ndarray,
    labels: np.ndarray,
    test_slice: slice,
    model,
    device: str,
    batch_size: int = 32,
) -> float:
    """Наш pipeline: WindowDataset, склейка окон, SE, adjbestf1 на test."""
    test_ds = WindowDataset(values, labels, test_slice, STRIDE_EVAL)
    recon = reconstruct_part(model, test_ds, batch_size=batch_size, device=device)
    test_x = values[test_slice]
    scores = score_from_recon(test_x, recon, kind="se")
    return float(adjbestf1(labels[test_slice], scores))


@dataclass
class CheckpointRow:
    check: str
    source: str
    value: float
    reference: float
    tolerance: float
    passed: bool
    detail: str = ""

    def to_dict(self) -> dict:
        return {
            "check": self.check,
            "source": self.source,
            "value": self.value,
            "reference": self.reference,
            "tolerance": self.tolerance,
            "passed": self.passed,
            "detail": self.detail,
        }


def run_protocol_checkpoints(
    model_size: str = "large",
    device: str | None = None,
    batch_size: int = 32,
    seed: int = 42,
    dry_run: bool = False,
) -> pd.DataFrame:
    """Checkpoint A (жёсткий) + информационная строка txt; B только в unit-тестах."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[CheckpointRow] = []

    if dry_run:
        rows = [
            CheckpointRow("A", "our_pipeline_moment_out_header0", float("nan"), CHECK_A_REFERENCE, CHECK_A_TOLERANCE, True, "dry_run_skipped"),
            CheckpointRow("info", "our_pipeline_ucr_txt", float("nan"), INFO_TXT_REFERENCE, 0.0, True, "dry_run_skipped"),
        ]
        df = pd.DataFrame([r.to_dict() for r in rows])
        df.to_csv(RESULTS_DIR / "protocol_checkpoint.csv", index=False)
        return df

    control_randomness(seed)
    if device is None:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"

    scaled_out, labels_out = load_series_moment_out_header0()
    test_slice_out = slice(TRAIN_END_MOMENT, len(scaled_out))
    model = load_moment_model(model_size, finetune=False, device=device)

    adj_out = pipeline_zero_shot_adj_best_f1(
        scaled_out, labels_out, test_slice_out, model, device, batch_size
    )
    a_ok = abs(adj_out - CHECK_A_REFERENCE) <= CHECK_A_TOLERANCE
    rows.append(
        CheckpointRow(
            "A",
            "our_pipeline_moment_out_header0",
            adj_out,
            CHECK_A_REFERENCE,
            CHECK_A_TOLERANCE,
            a_ok,
            f"citation=tutorial_anomaly_detection.ipynb |ours-ref|={abs(adj_out - CHECK_A_REFERENCE):.6f}",
        )
    )

    ctx = prepare_series_context(198, main_series=True)
    adj_txt = pipeline_zero_shot_adj_best_f1(
        ctx["values"],
        ctx["labels"],
        ctx["splits"]["test"],
        model,
        device,
        batch_size,
    )
    rows.append(
        CheckpointRow(
            "info",
            "our_pipeline_ucr_txt",
            adj_txt,
            INFO_TXT_REFERENCE,
            0.0,
            True,
            f"informational_only expected~{INFO_TXT_REFERENCE}",
        )
    )

    df = pd.DataFrame([r.to_dict() for r in rows])
    df.to_csv(RESULTS_DIR / "protocol_checkpoint.csv", index=False)

    if not a_ok:
        raise RuntimeError(
            f"Checkpoint A FAILED: adj_best_f1={adj_out:.6f}, ref={CHECK_A_REFERENCE}, "
            f"tolerance={CHECK_A_TOLERANCE}"
        )
    return df