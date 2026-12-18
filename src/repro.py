"""Воспроизводимость: seed и печать версий."""

from __future__ import annotations

import importlib.metadata
import platform
import random
from typing import Any

import numpy as np

# Единый seed прогоняется через numpy/torch/momentfm — сверка с манифестом.
# collect_versions в манифест: при расхождении версий метрики несопоставимы.
# cudnn deterministic жертвует скоростью ради побитовой повторяемости GPU.


def control_randomness(seed: int) -> None:
    """Фиксирует генераторы random, numpy и torch/cudnn.

    Параметры:
        seed: целое значение seed.
    Возвращает:
        None.
    """
    # Сначала stdlib/numpy — torch и momentfm могут опираться на те же seed.
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    # moment_control донастраивает внутренние RNG momentfm, если пакет есть.
    try:
        from momentfm.utils.utils import control_randomness as moment_control

        moment_control(seed)
    except (ImportError, AttributeError):
        pass


def collect_versions() -> dict[str, Any]:
    """Собирает версии ключевых пакетов и сведения о железе.

    Возвращает:
        Словарь с версиями и метаданными среды.
    """
    # Версии pip-пакетов и сведения о CUDA при наличии torch.
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    # None для отсутствующего пакета — явно, а не падение при сборе манифеста.
    for pkg in (
        "momentfm",
        "torch",
        "numpy",
        "pandas",
        "scikit-learn",
        "transformers",
        "scipy",
    ):
        try:
            info[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            info[pkg] = None
    # CUDA-поля только при torch: CPU-only прогон не должен ломать collect.
    try:
        import torch

        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["cuda_device"] = torch.cuda.get_device_name(0)
            info["cuda_memory_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 1e9, 2
            )
        else:
            info["cuda_device"] = None
    except ImportError:
        info["cuda_available"] = False
        info["cuda_device"] = None
    return info


def print_versions() -> dict[str, Any]:
    """Печатает версии и возвращает тот же словарь, что collect_versions.

    Возвращает:
        Словарь версий.
    """
    info = collect_versions()
    for key, val in info.items():
        print(f"{key}: {val}")
    return info
