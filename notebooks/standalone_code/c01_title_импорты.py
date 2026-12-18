# @title Импорты
from __future__ import annotations
import hashlib, json, os, random, re, sys, time, traceback, urllib.request, zipfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from pprint import pformat
from typing import Any, Callable, Dict, List, Literal, Optional, Union
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
try:
    from momentfm import MOMENTPipeline
except ImportError:
    MOMENTPipeline = None  # type: ignore[misc, assignment]
try:
    from momentfm.utils.masking import Masking
except ImportError:
    Masking = None  # type: ignore[misc, assignment]
try:
    from momentfm.utils.anomaly_detection_metrics import adjbestf1, adjust_predicts
except ImportError:

    def adjust_predicts(score, label, threshold=None, pred=None, calc_latency=False):
        """Point adjustment: расширяет предсказания внутри размеченных аномалий."""
        score = np.asarray(score)
        label = np.asarray(label)
        predict = (score < threshold) if pred is None else pred.copy()
        actual = label > 0.1
        anomaly_state = False
        for i in range(len(score)):
            if actual[i] and predict[i] and not anomaly_state:
                anomaly_state = True
                for j in range(i, 0, -1):
                    if not actual[j]:
                        break
                    if not predict[j]:
                        predict[j] = True
            elif not actual[i]:
                anomaly_state = False
            if anomaly_state:
                predict[i] = True
        return predict

    def adjbestf1(y_true, y_scores, n_splits=100):
        """Adjusted best F1: лучший F1 после PA по сетке порогов на тесте."""
        thresholds = np.linspace(y_scores.min(), y_scores.max(), n_splits)
        best = 0.0
        for threshold in thresholds:
            y_pred = y_scores >= threshold
            y_pred = adjust_predicts(
                score=y_scores, label=(y_true > 0), pred=y_pred, threshold=None,
            )
            tp = np.sum(y_pred * y_true)
            fp = np.sum(y_pred * (1 - y_true))
            fn = np.sum((1 - y_pred) * y_true)
            p = tp / (tp + fp + 1e-5)
            r = tp / (tp + fn + 1e-5)
            best = max(best, 2 * p * r / (p + r + 1e-5))
        return best

try:
    from momentfm.utils.utils import control_randomness as moment_control_randomness
except (ImportError, AttributeError):
    moment_control_randomness = None
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False