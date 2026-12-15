"""Контрольные точки A и B перед основным прогоном."""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from src.config import PROJECT_ROOT, RESULTS_DIR, STRIDE_EVAL
from src.metrics import adjbestf1
from src.moment_model import load_moment_model, reconstruct_part
from src.pipeline_main import prepare_series_context
from src.repro import control_randomness
from src.scores import score_from_recon
from src.windows import WindowDataset

OUT_PATH = (
    PROJECT_ROOT
    / "data/moment_tutorial/198_UCR_Anomaly_tiltAPB2_50000_124159_124985.out"
)
OUT_URL = (
    "https://github.com/moment-timeseries-foundation-model/moment/raw/main/data/"
    "198_UCR_Anomaly_tiltAPB2_50000_124159_124985.out"
)
TRAIN_END_MOMENT = 50000
SEQ = 512

CHECK_A_REFERENCE = 0.968910
CHECK_A_TOLERANCE = 0.005
CHECK_A_MIN = CHECK_A_REFERENCE - CHECK_A_TOLERANCE
CHECK_B_EQ_TOL = 1e-6
CHECK_B_REFERENCE = 0.921957


def ensure_out_file() -> Path:
    """Скачивает .out туториала при отсутствии."""
    if OUT_PATH.is_file():
        return OUT_PATH
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(OUT_URL, OUT_PATH)
    return OUT_PATH


def load_series_moment_out_header0() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Полный ряд: значения raw, scaled (scaler 0–50k), метки — как AnomalyDetectionDataset."""
    ensure_out_file()
    df = pd.read_csv(OUT_PATH)
    df.interpolate(inplace=True, method="cubic")
    labels = df.iloc[:, -1].values.astype(np.int64)
    raw = df.iloc[:, 0].values.astype(np.float64)
    scaler = StandardScaler()
    scaler.fit(raw[:TRAIN_END_MOMENT].reshape(-1, 1))
    scaled = scaler.transform(raw.reshape(-1, 1)).ravel()
    return raw, scaled, labels


class TutorialWindows(torch.utils.data.Dataset):
    """Окна test, stride 512 (код туториала)."""

    def __init__(self, values: np.ndarray, labels: np.ndarray):
        self.data = values
        self.labels = labels
        self.length = len(values)

    def __len__(self) -> int:
        return self.length // SEQ + 1

    def __getitem__(self, index: int):
        start = SEQ * index
        end = start + SEQ
        mask = np.ones(SEQ, dtype=np.float32)
        if end > self.length:
            start = self.length - SEQ
            end = None
        x = self.data[start:end].reshape(1, SEQ).astype(np.float32)
        lab = self.labels[start:end].reshape(1, SEQ).astype(np.int64)
        return torch.tensor(x), torch.tensor(mask), torch.tensor(lab)


def tutorial_code_adj_best_f1(
    test_values: np.ndarray,
    test_labels: np.ndarray,
    model,
    device: str,
    batch_size: int = 64,
) -> float:
    """Незменённая логика туториала: батчи, склейка n_unique, SE, adjbestf1."""
    ds = TutorialWindows(test_values, test_labels)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    trues, preds, labs = [], [], []
    model.eval()
    with torch.no_grad():
        for batch_x, batch_masks, batch_labels in loader:
            batch_x = batch_x.to(device).float()
            batch_masks = batch_masks.to(device)
            out = model(x_enc=batch_x, input_mask=batch_masks)
            trues.append(batch_x.detach().squeeze().cpu().numpy())
            preds.append(out.reconstruction.detach().squeeze().cpu().numpy())
            labs.append(batch_labels.detach().cpu().numpy())
    trues = np.concatenate(trues, axis=0).reshape(-1)
    preds = np.concatenate(preds, axis=0).reshape(-1)
    labels = np.concatenate(labs, axis=0).reshape(-1)
    length = len(test_values)
    n_unique = SEQ - trues.shape[0] + length
    pref = SEQ * (length // SEQ)
    trues = np.concatenate([trues[:pref], trues[-n_unique:]])
    preds = np.concatenate([preds[:pref], preds[-n_unique:]])
    labels = np.concatenate([labels[:pref], labels[-n_unique:]])
    scores = (trues - preds) ** 2
    return float(adjbestf1(labels, scores))


def our_pipeline_adj_best_f1(
    values: np.ndarray,
    labels: np.ndarray,
    test_slice: slice,
    model,
    device: str,
    batch_size: int = 32,
) -> float:
    """Наш pipeline: WindowDataset, stitch_moment_tutorial, SE, adjbestf1."""
    test_ds = WindowDataset(values, labels, test_slice, STRIDE_EVAL)
    recon = reconstruct_part(model, test_ds, batch_size=batch_size, device=device)
    test_x = values[test_slice]
    scores = score_from_recon(test_x, recon, kind="se")
    test_y = labels[test_slice]
    return float(adjbestf1(test_y, scores))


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
    """Выполняет проверки A и B; при dry_run — пропуск с passed=True."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[CheckpointRow] = []

    if dry_run:
        for spec in (
            ("A", "our_pipeline_moment_out", CHECK_A_MIN, CHECK_A_TOLERANCE),
            ("A", "tutorial_code_moment_out", CHECK_A_REFERENCE, CHECK_A_TOLERANCE),
            ("B", "our_pipeline_ucr_txt", CHECK_B_REFERENCE, CHECK_B_EQ_TOL),
            ("B", "tutorial_code_ucr_txt", CHECK_B_REFERENCE, CHECK_B_EQ_TOL),
        ):
            rows.append(
                CheckpointRow(
                    check=spec[0],
                    source=spec[1],
                    value=float("nan"),
                    reference=spec[2],
                    tolerance=spec[3],
                    passed=True,
                    detail="dry_run_skipped",
                )
            )
        df = pd.DataFrame([r.to_dict() for r in rows])
        df.to_csv(RESULTS_DIR / "protocol_checkpoint.csv", index=False)
        return df

    control_randomness(seed)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    _, scaled_out, labels_out = load_series_moment_out_header0()
    test_slice_out = slice(TRAIN_END_MOMENT, len(scaled_out))

    model = load_moment_model(model_size, finetune=False, device=device)

    ours_a = our_pipeline_adj_best_f1(
        scaled_out, labels_out, test_slice_out, model, device, batch_size
    )
    tut_a = tutorial_code_adj_best_f1(
        scaled_out[test_slice_out],
        labels_out[test_slice_out],
        model,
        device,
    )
    diff_a_tut = abs(ours_a - tut_a)
    rows.append(
        CheckpointRow(
            "A",
            "our_pipeline_moment_out_header0",
            ours_a,
            CHECK_A_REFERENCE,
            CHECK_A_TOLERANCE,
            abs(ours_a - CHECK_A_REFERENCE) <= CHECK_A_TOLERANCE,
            f"|ours-ref|={abs(ours_a - CHECK_A_REFERENCE):.6f}",
        )
    )
    rows.append(
        CheckpointRow(
            "A",
            "tutorial_code_moment_out_header0",
            tut_a,
            CHECK_A_REFERENCE,
            CHECK_A_TOLERANCE,
            abs(tut_a - CHECK_A_REFERENCE) <= CHECK_A_TOLERANCE,
            f"|tutorial-ref|={abs(tut_a - CHECK_A_REFERENCE):.6f}",
        )
    )
    rows.append(
        CheckpointRow(
            "A",
            "delta_ours_minus_tutorial_code",
            ours_a - tut_a,
            0.0,
            CHECK_A_TOLERANCE,
            diff_a_tut <= CHECK_A_TOLERANCE,
            f"|delta|={diff_a_tut:.9f}",
        )
    )

    ctx = prepare_series_context(198, main_series=True)
    values_txt = ctx["values"]
    labels_txt = ctx["labels"]
    test_sl = ctx["splits"]["test"]
    ours_b = our_pipeline_adj_best_f1(
        values_txt, labels_txt, test_sl, model, device, batch_size
    )
    tut_b = tutorial_code_adj_best_f1(
        values_txt[test_sl],
        labels_txt[test_sl],
        model,
        device,
    )
    delta_b = abs(ours_b - tut_b)
    b_ok = delta_b < CHECK_B_EQ_TOL
    rows.append(
        CheckpointRow(
            "B",
            "our_pipeline_ucr_txt",
            ours_b,
            CHECK_B_REFERENCE,
            CHECK_B_EQ_TOL,
            b_ok,
            f"ref_run5={CHECK_B_REFERENCE}",
        )
    )
    rows.append(
        CheckpointRow(
            "B",
            "tutorial_code_ucr_txt",
            tut_b,
            CHECK_B_REFERENCE,
            CHECK_B_EQ_TOL,
            b_ok,
            f"ref_run5={CHECK_B_REFERENCE}",
        )
    )
    rows.append(
        CheckpointRow(
            "B",
            "delta_ours_minus_tutorial_code",
            ours_b - tut_b,
            0.0,
            CHECK_B_EQ_TOL,
            b_ok,
            f"|delta|={delta_b:.12f}",
        )
    )

    df = pd.DataFrame([r.to_dict() for r in rows])
    df.to_csv(RESULTS_DIR / "protocol_checkpoint.csv", index=False)

    if not rows[0].passed:
        raise RuntimeError(
            f"Checkpoint A FAILED: our_pipeline adj_best_f1={ours_a:.6f}, "
            f"ref={CHECK_A_REFERENCE}, need |diff|<={CHECK_A_TOLERANCE}"
        )
    if not b_ok:
        raise RuntimeError(
            f"Checkpoint B FAILED: ours={ours_b:.12f} tutorial={tut_b:.12f} |delta|={delta_b:.12e}"
        )
    return df


def assert_checkpoints_passed(df: pd.DataFrame) -> None:
    """Проверяет, что ключевые строки пройдены."""
    a = df[df["source"] == "our_pipeline_moment_out_header0"]
    b = df[df["source"] == "delta_ours_minus_tutorial_code"]
    if a.empty or not bool(a["passed"].iloc[0]):
        raise RuntimeError("Checkpoint A failed")
    if b.empty or not bool(b["passed"].iloc[0]):
        raise RuntimeError("Checkpoint B failed")