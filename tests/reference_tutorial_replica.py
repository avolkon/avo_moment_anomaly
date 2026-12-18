# Референсная копия фрагментов ноутбука MOMENT anomaly_detection — ТОЛЬКО для
# тестов эквивалентности (checkpoint B, scripts/compare_out_vs_txt.py, diagnose).
# Не импортировать из src/, run_full_pipeline или Colab-лаунчера.
#
# Источник (ячеи инференса и склейки test):
# https://github.com/moment-timeseries-foundation-model/moment/blob/main/tutorials/anomaly_detection.ipynb

"""Референсная реплика туториала MOMENT: только для тестов согласованности с .out."""

from __future__ import annotations

from typing import Literal, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from momentfm.utils.anomaly_detection_metrics import adjbestf1

SEQ_LEN = 512
OUT_TRAIN_END = 50000


def load_tutorial_out_series(
    path,
    header: Union[Literal["none"], int] = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Загрузка .out как в туториале (header=0) или полный ряд (header=None)."""
    from sklearn.preprocessing import StandardScaler

    if header == "none":
        df = pd.read_csv(path, header=None)
    else:
        df = pd.read_csv(path, header=0)
    col = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    col.interpolate(method="cubic", inplace=True)
    raw = col.values.astype(np.float64)
    labels = df.iloc[:, -1].fillna(0).values.astype(np.int64)
    scaler = StandardScaler()
    scaler.fit(raw[:OUT_TRAIN_END].reshape(-1, 1))
    scaled = scaler.transform(raw.reshape(-1, 1)).ravel()
    return scaled, labels


class _ReferenceTutorialWindows(torch.utils.data.Dataset):
    """Окна test, stride 512 — как AnomalyDetectionDataset в туториале."""

    def __init__(self, values: np.ndarray, labels: np.ndarray):
        """Сохраняет масштабированный ряд и метки для окон test."""
        self.data = values
        self.labels = labels
        self.length = len(values)

    def __len__(self) -> int:
        """Число окон при stride 512, как в AnomalyDetectionDataset."""
        return self.length // SEQ_LEN + 1

    def __getitem__(self, index: int):
        """Окно длины 512; хвостовое окно выравнивается по концу ряда."""
        start = SEQ_LEN * index
        end = start + SEQ_LEN
        mask = np.ones(SEQ_LEN, dtype=np.float32)
        if end > self.length:
            start = self.length - SEQ_LEN
            end = None
        x = self.data[start:end].reshape(1, SEQ_LEN).astype(np.float32)
        lab = self.labels[start:end].reshape(1, SEQ_LEN).astype(np.int64)
        return torch.tensor(x), torch.tensor(mask), torch.tensor(lab)


def reference_adj_best_f1_on_test(
    test_values: np.ndarray,
    test_labels: np.ndarray,
    model,
    device: str,
    batch_size: int = 64,
) -> float:
    """Реплика tutorial notebook: infer → stitch n_unique → SE → adjbestf1."""
    # Батчевый инференс, склейка pref+n_unique и adjbestf1 по SE.
    ds = _ReferenceTutorialWindows(test_values, test_labels)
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
    n_unique = SEQ_LEN - trues.shape[0] + length
    pref = SEQ_LEN * (length // SEQ_LEN)
    trues = np.concatenate([trues[:pref], trues[-n_unique:]])
    preds = np.concatenate([preds[:pref], preds[-n_unique:]])
    labels = np.concatenate([labels[:pref], labels[-n_unique:]])
    scores = (trues - preds) ** 2
    return float(adjbestf1(labels, scores))