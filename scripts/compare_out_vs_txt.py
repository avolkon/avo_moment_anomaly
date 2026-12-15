#!/usr/bin/env python3
"""Сравнение .out (туториал MOMENT) и txt (UCR) + adj_best_f1 zero-shot large."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from momentfm.utils.anomaly_detection_metrics import adjbestf1

from src.moment_model import load_moment_model
from src.repro import control_randomness
from src.ucr import load_ucr_series

OUT_PATH = _ROOT / "data/moment_tutorial/198_UCR_Anomaly_tiltAPB2_50000_124159_124985.out"
OUT_URL = (
    "https://github.com/moment-timeseries-foundation-model/moment/raw/main/data/"
    "198_UCR_Anomaly_tiltAPB2_50000_124159_124985.out"
)


def ensure_out_file() -> None:
    """Скачивает .out из репозитория MOMENT при отсутствии."""
    if OUT_PATH.is_file():
        return
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    import urllib.request

    urllib.request.urlretrieve(OUT_URL, OUT_PATH)
SERIES_NAME = "198_UCR_Anomaly_tiltAPB2_50000_124159_124985"
SEQ = 512
TRAIN_END = 50000
RESULTS_CSV = _ROOT / "results/compare_out_vs_txt.csv"


@dataclass
class PreparedTest:
    source: str
    values_scaled_test: np.ndarray
    labels_test: np.ndarray
    train_fit_slice: slice
    n_rows_full: int
    n_test: int
    label_anomaly_start_0b: int | None
    label_anomaly_end_0b: int | None
    n_anomaly_points: int
    scaler_mean: float
    scaler_scale: float
    first_value_raw: float
    read_csv_header_default: bool


def load_moment_buggy_out() -> PreparedTest:
    """Как momentfm AnomalyDetectionDataset (read_csv с header=0 по умолчанию)."""
    df = pd.read_csv(OUT_PATH)
    df.interpolate(inplace=True, method="cubic")
    labels = df.iloc[:, -1].values
    timeseries = df.iloc[:, 0].values.reshape(-1, 1)
    scaler = StandardScaler()
    scaler.fit(timeseries[:TRAIN_END])
    ts = scaler.transform(timeseries).ravel()
    test_vals = ts[TRAIN_END:]
    test_lab = labels[TRAIN_END:]
    a_idx = np.where(test_lab > 0)[0]
    return PreparedTest(
        source="moment_out_read_csv_header0",
        values_scaled_test=test_vals,
        labels_test=test_lab.astype(np.int64),
        train_fit_slice=slice(0, TRAIN_END),
        n_rows_full=len(df),
        n_test=len(test_vals),
        label_anomaly_start_0b=int(a_idx.min()) if len(a_idx) else None,
        label_anomaly_end_0b=int(a_idx.max()) if len(a_idx) else None,
        n_anomaly_points=int(np.sum(test_lab > 0)),
        scaler_mean=float(scaler.mean_[0]),
        scaler_scale=float(scaler.scale_[0]),
        first_value_raw=float(timeseries[0, 0]),
        read_csv_header_default=True,
    )


def load_out_correct_csv() -> PreparedTest:
    """Тот же .out, но read_csv(header=None) — без потери строки."""
    df = pd.read_csv(OUT_PATH, header=None)
    df.interpolate(inplace=True, method="cubic")
    labels = df.iloc[:, -1].values
    timeseries = df.iloc[:, 0].values.reshape(-1, 1)
    scaler = StandardScaler()
    scaler.fit(timeseries[:TRAIN_END])
    ts = scaler.transform(timeseries).ravel()
    test_vals = ts[TRAIN_END:]
    test_lab = labels[TRAIN_END:]
    a_idx = np.where(test_lab > 0)[0]
    return PreparedTest(
        source="moment_out_header_none",
        values_scaled_test=test_vals,
        labels_test=test_lab.astype(np.int64),
        train_fit_slice=slice(0, TRAIN_END),
        n_rows_full=len(df),
        n_test=len(test_vals),
        label_anomaly_start_0b=int(a_idx.min()) if len(a_idx) else None,
        label_anomaly_end_0b=int(a_idx.max()) if len(a_idx) else None,
        n_anomaly_points=int(np.sum(test_lab > 0)),
        scaler_mean=float(scaler.mean_[0]),
        scaler_scale=float(scaler.scale_[0]),
        first_value_raw=float(timeseries[0, 0]),
        read_csv_header_default=False,
    )


def load_ucr_txt_protocol() -> PreparedTest:
    """Наш txt: метки из имени файла, scaler на fit 0–40k."""
    s = load_ucr_series(uid=198)
    scaler = StandardScaler()
    scaler.fit(s.values[:40000].reshape(-1, 1))
    ts = scaler.transform(s.values.reshape(-1, 1)).ravel()
    test_vals = ts[50000:]
    test_lab = s.labels[50000:]
    a_idx = np.where(test_lab > 0)[0]
    return PreparedTest(
        source="ucr_txt_fit_40k",
        values_scaled_test=test_vals,
        labels_test=test_lab.astype(np.int64),
        train_fit_slice=slice(0, 40000),
        n_rows_full=len(s.values),
        n_test=len(test_vals),
        label_anomaly_start_0b=int(a_idx.min()) if len(a_idx) else None,
        label_anomaly_end_0b=int(a_idx.max()) if len(a_idx) else None,
        n_anomaly_points=int(np.sum(test_lab > 0)),
        scaler_mean=float(scaler.mean_[0]),
        scaler_scale=float(scaler.scale_[0]),
        first_value_raw=float(s.values[0]),
        read_csv_header_default=False,
    )


def load_ucr_txt_tutorial_scaler() -> PreparedTest:
    """Txt + scaler на train 0–50k (как туториал, без read_csv-бага)."""
    s = load_ucr_series(uid=198)
    scaler = StandardScaler()
    scaler.fit(s.values[:50000].reshape(-1, 1))
    ts = scaler.transform(s.values.reshape(-1, 1)).ravel()
    test_vals = ts[50000:]
    test_lab = s.labels[50000:]
    a_idx = np.where(test_lab > 0)[0]
    return PreparedTest(
        source="ucr_txt_scaler_50k",
        values_scaled_test=test_vals,
        labels_test=test_lab.astype(np.int64),
        train_fit_slice=slice(0, 50000),
        n_rows_full=len(s.values),
        n_test=len(test_vals),
        label_anomaly_start_0b=int(a_idx.min()) if len(a_idx) else None,
        label_anomaly_end_0b=int(a_idx.max()) if len(a_idx) else None,
        n_anomaly_points=int(np.sum(test_lab > 0)),
        scaler_mean=float(scaler.mean_[0]),
        scaler_scale=float(scaler.scale_[0]),
        first_value_raw=float(s.values[0]),
        read_csv_header_default=False,
    )


class TutorialWindows(torch.utils.data.Dataset):
    """AnomalyDetectionDataset test-окна (stride 512)."""

    def __init__(self, values: np.ndarray, labels: np.ndarray):
        self.data = values
        self.labels = labels
        self.length = len(values)
        self.stride = 512

    def __len__(self):
        return self.length // self.stride + 1

    def __getitem__(self, index):
        start = self.stride * index
        end = start + SEQ
        mask = np.ones(SEQ, dtype=np.float32)
        if end > self.length:
            start = self.length - SEQ
            end = None
        x = self.data[start:end].reshape(1, SEQ).astype(np.float32)
        lab = self.labels[start:end].reshape(1, SEQ).astype(np.int64)
        return torch.tensor(x), torch.tensor(mask), torch.tensor(lab)


def run_tutorial_adj_f1(prep: PreparedTest, model, device: str) -> float:
    """Точный код туториала: инференс + склейка + SE + adjbestf1."""
    ds = TutorialWindows(prep.values_scaled_test, prep.labels_test)
    loader = DataLoader(ds, batch_size=64, shuffle=False)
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
    length = prep.n_test
    n_unique = SEQ - trues.shape[0] + length
    pref = SEQ * (length // SEQ)
    trues = np.concatenate([trues[:pref], trues[-n_unique:]])
    preds = np.concatenate([preds[:pref], preds[-n_unique:]])
    labels = np.concatenate([labels[:pref], labels[-n_unique:]])
    scores = (trues - preds) ** 2
    return float(adjbestf1(labels, scores))


def diff_report(a: PreparedTest, b: PreparedTest) -> dict:
    """Различия между двумя подготовками."""
    min_len = min(len(a.values_scaled_test), len(b.values_scaled_test))
    va = a.values_scaled_test[:min_len]
    vb = b.values_scaled_test[:min_len]
    la = a.labels_test[:min_len]
    lb = b.labels_test[:min_len]
    return {
        "compare": f"{a.source}_vs_{b.source}",
        "n_test_a": a.n_test,
        "n_test_b": b.n_test,
        "row_offset_moment_bug_vs_txt": a.n_rows_full - 128767 if "header0" in a.source else 0,
        "max_abs_value_diff": float(np.max(np.abs(va - vb))),
        "mean_abs_value_diff": float(np.mean(np.abs(va - vb))),
        "n_label_mismatches": int(np.sum(la != lb)),
        "anomaly_start_a": a.label_anomaly_start_0b,
        "anomaly_start_b": b.label_anomaly_start_0b,
        "anomaly_end_a": a.label_anomaly_end_0b,
        "anomaly_end_b": b.label_anomaly_end_0b,
        "n_anomaly_a": a.n_anomaly_points,
        "n_anomaly_b": b.n_anomaly_points,
        "scaler_mean_a": a.scaler_mean,
        "scaler_mean_b": b.scaler_mean,
        "first_raw_a": a.first_value_raw,
        "first_raw_b": b.first_value_raw,
    }


def main() -> int:
    ensure_out_file()
    control_randomness(42)
    device = "cpu"
    prep_bug = load_moment_buggy_out()
    prep_out_ok = load_out_correct_csv()
    prep_txt = load_ucr_txt_tutorial_scaler()
    prep_txt40 = load_ucr_txt_protocol()

    print("Загрузка MOMENT-large...")
    model = load_moment_model("large", False, device)

    rows = []
    for prep in (prep_bug, prep_out_ok, prep_txt, prep_txt40):
        print(f"Инференс {prep.source}...")
        f1 = run_tutorial_adj_f1(prep, model, device)
        rows.append(
            {
                "source": prep.source,
                "adj_best_f1": f1,
                "n_rows_full": prep.n_rows_full,
                "n_test": prep.n_test,
                "train_fit_end": prep.train_fit_slice.stop,
                "test_start_global": TRAIN_END,
                "anomaly_start_test_local_0b": prep.label_anomaly_start_0b,
                "anomaly_end_test_local_0b": prep.label_anomaly_end_0b,
                "n_anomaly_points": prep.n_anomaly_points,
                "scaler_mean": prep.scaler_mean,
                "scaler_scale": prep.scaler_scale,
                "first_value_raw": prep.first_value_raw,
                "read_csv_header_default": prep.read_csv_header_default,
            }
        )

    diffs = [
        diff_report(prep_bug, prep_txt),
        diff_report(prep_bug, prep_out_ok),
        diff_report(prep_out_ok, prep_txt),
    ]
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_CSV, index=False)
    pd.DataFrame(diffs).to_csv(
        RESULTS_CSV.with_name("compare_out_vs_txt_diffs.csv"), index=False
    )
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())