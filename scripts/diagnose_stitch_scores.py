#!/usr/bin/env python3
"""Сравнение adj_best_f1: реплика кода туториала vs наш пайплайн."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from momentfm.utils.anomaly_detection_metrics import adjbestf1

from src.moment_model import load_moment_model
from src.repro import control_randomness
from src.ucr import load_ucr_series
from src.windows import WindowDataset, stitch_moment_tutorial

SEQ = 512


class TutorialTestWindows(torch.utils.data.Dataset):
    """Окна test как AnomalyDetectionDataset (stride 512)."""

    def __init__(self, values: np.ndarray, labels: np.ndarray):
        self.values = values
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
        x = self.values[start:end].reshape(1, SEQ).astype(np.float32)
        lab = self.labels[start:end].reshape(1, SEQ).astype(np.int64)
        if end is None:
            # already handled
            pass
        return torch.tensor(x), torch.tensor(mask), torch.tensor(lab)


def stitch_tutorial_flat(trues, preds, labels, length):
    trues = np.asarray(trues).reshape(-1)
    preds = np.asarray(preds).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    n_unique = SEQ - trues.shape[0] + length
    pref = SEQ * (length // SEQ)
    trues = np.concatenate([trues[:pref], trues[-n_unique:]])
    preds = np.concatenate([preds[:pref], preds[-n_unique:]])
    labels = np.concatenate([labels[:pref], labels[-n_unique:]])
    return trues, preds, labels


def run_tutorial_code(values, labels, model, device):
    ds = TutorialTestWindows(values, labels)
    loader = DataLoader(ds, batch_size=64, shuffle=False)
    trues, preds, labs = [], [], []
    model.eval()
    with torch.no_grad():
        for batch_x, batch_masks, batch_labels in loader:
            batch_x = batch_x.to(device).float()
            batch_masks = batch_masks.to(device)
            out = model(x_enc=batch_x, input_mask=batch_masks)
            trues.append(batch_x.squeeze().cpu().numpy())
            preds.append(out.reconstruction.squeeze().cpu().numpy())
            labs.append(batch_labels.squeeze().cpu().numpy())
    trues = np.concatenate(trues, axis=0)
    preds = np.concatenate(preds, axis=0)
    labels = np.concatenate(labs, axis=0)
    trues, preds, labels = stitch_tutorial_flat(trues, preds, labels, len(values))
    scores = (trues - preds) ** 2
    return float(adjbestf1(labels, scores))


def run_our_pipeline(values, labels, model, device):
    from src.moment_model import reconstruct_part

    ds = WindowDataset(values, labels, slice(0, len(values)), 512)
    recon = reconstruct_part(model, ds, 32, device=device)
    scores = (values - recon) ** 2
    return float(adjbestf1(labels, scores))


def main():
    control_randomness(42)
    device = "cpu"
    s = load_ucr_series(uid=198)
    scaler = StandardScaler()
    scaler.fit(s.values[:50000].reshape(-1, 1))
    test_vals = scaler.transform(s.values[50000:].reshape(-1, 1)).ravel()
    test_lab = s.labels[50000:]

    model = load_moment_model("large", False, device)
    a = run_tutorial_code(test_vals, test_lab, model, device)
    b = run_our_pipeline(test_vals, test_lab, model, device)
    print(f"tutorial replica adj_best_f1: {a:.4f}")
    print(f"our reconstruct_part adj_best_f1: {b:.4f}")
    print(f"max |recon diff| will run if mismatch...")
    return 0


if __name__ == "__main__":
    main()