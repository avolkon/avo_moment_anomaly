"""Константы, пути и конфигурация прогона."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
UCR_DIR = DATA_DIR / "ucr_anomaly"
MANIFEST_PATH = DATA_DIR / "ucr_selected_manifest.json"
RESULTS_DIR = PROJECT_ROOT / "results"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

SEQ_LEN = 512
PATCH_LEN = 8
STRIDE_FIT = 128
STRIDE_EVAL = 512

MAIN_SERIES_ID = 198
VAL_FRAC_MAIN = 0.2
# Для ряда 198: fit [0, 40000), val [40000, 50000), test [50000, L)
MAIN_FIT_END = 40_000
MAIN_VAL_END = 50_000

SEED = 42
MOMENT_COMMIT = "38f7310ad594100747ca2a8357e9c7ca7d323e0e"
MOMENT_MODEL_LARGE = "AutonLab/MOMENT-1-large"
MOMENT_MODEL_SMALL = "AutonLab/MOMENT-1-small"

PANEL_SERIES_IDS = [198, 199, 152, 167, 195, 182, 209, 163]
PANEL_SHORTEST_ID = 152

BASELINE_ORDER = ["B0_zscore", "B1_moving_average", "B2_isolation_forest"]

# Жёсткие границы 198 зафиксированы в протоколе — не подбираем по val.
# panel_val_frac=0.2 для коротких UCR: единое правило разбиения панели.
# stride_eval=512 на инференсе — реже окна, чем stride_fit при обучении.
# config_sha256 — контроль целостности run_config между этапами и машинами.
# MOMENT_COMMIT пинует веса; model_size влияет на VRAM и время finetune.
# trial_run и run_budget_min — укороченный прогон без смены остальных полей.

DEFAULT_CONFIG: dict[str, Any] = {
    "seed": SEED,
    "seq_len": SEQ_LEN,
    "stride_fit": STRIDE_FIT,
    "stride_eval": STRIDE_EVAL,
    "main_series_id": MAIN_SERIES_ID,
    "main_fit_end": MAIN_FIT_END,
    "main_val_end": MAIN_VAL_END,
    "panel_series_ids": PANEL_SERIES_IDS,
    "panel_val_frac": VAL_FRAC_MAIN,
    "model_size": "large",
    "max_epochs_main": 15,
    "max_epochs_panel": 10,
    "finetune_lr": 1e-4,
    "finetune_batch_size": 16,
    "finetune_patience": 3,
    "finetune_mask_ratio": 0.3,
    "finetune_grad_clip": 1.0,
    "inference_batch_size": 32,
    "threshold_rule": "max",
    "best_baseline": None,
    "trial_run": False,
    "run_budget_min": None,
    "stage_timeout_s": None,
    "moment_commit": MOMENT_COMMIT,
}


def config_for_hash(config: dict[str, Any]) -> dict[str, Any]:
    """Канонический словарь для хэша (без поля config_sha256)."""
    return {k: v for k, v in config.items() if k != "config_sha256"}


def config_sha256(config: dict[str, Any]) -> str:
    """Возвращает sha256 канонического JSON конфигурации без config_sha256.

    Параметры:
        config: словарь конфигурации прогона.
    Возвращает:
        Шестнадцатеричный хэш sha256.
    """
    payload = json.dumps(
        config_for_hash(config), sort_keys=True, ensure_ascii=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_config_sha256(config: dict[str, Any]) -> str:
    """Проверяет совпадение config_sha256 в файле с пересчётом.

    Параметры:
        config: загруженный run_config.json.
    Возвращает:
        Хэш при успехе.
    """
    # Падение здесь — признак ручной правки JSON или рассинхрона артефактов.
    stored = config.get("config_sha256")
    computed = config_sha256(config)
    if stored != computed:
        raise ValueError(
            f"config_sha256 не совпадает: в файле {stored}, "
            f"пересчёт {computed}"
        )
    return stored


def save_config(config: dict[str, Any], path: Path | None = None) -> Path:
    """Сохраняет конфигурацию в JSON с полем config_sha256.

    Параметры:
        config: словарь конфигурации.
        path: путь к файлу; по умолчанию results/run_config.json.
    Возвращает:
        Путь к сохранённому файлу.
    """
    # Хэш считаем по каноническому JSON до записи — одна истина для verify.
    path = path or RESULTS_DIR / "run_config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    out = dict(config)
    out["config_sha256"] = config_sha256(out)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    return path
