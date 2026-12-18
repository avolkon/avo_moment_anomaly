# @title Импорты
import hashlib
import importlib
import importlib.metadata
import importlib.util
import itertools
import json
import os
import platform
import random
import re
import time
import traceback
import urllib.request
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    auc,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from momentfm import MOMENTPipeline
from momentfm.utils.anomaly_detection_metrics import adjbestf1, adjust_predicts
from momentfm.utils.masking import Masking
from momentfm.utils.utils import (
    control_randomness as momentfm_control_randomness,
)

try:
    import google.colab

    IN_COLAB = True
except ImportError:
    IN_COLAB = False
