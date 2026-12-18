#!/usr/bin/env python3
# flake8: noqa: E501
"""Генерация notebooks/avo_moment_anomaly_UCR_standalone.ipynb (без import src)."""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_submission_notebook import code_cell, md_cell  # noqa: E402
from scripts.standalone_codegen import (  # noqa: E402
    bundle_block,
    load_src,
    manifest_list,
    notebook_config_dict,
    strip_src_imports,
)
from scripts.standalone_markdown import (  # noqa: E402
    S1_CONCLUSIONS,
    S1_INTRO,
    S2_CONCLUSIONS,
    S2_INTRO,
)

OUT = ROOT / "notebooks" / "avo_moment_anomaly_UCR_standalone.ipynb"
MOMENT_COMMIT = "38f7310ad594100747ca2a8357e9c7ca7d323e0e"
OUT_SHA = "afeabb56b00d9cba37a71a3ae3688b5528a73c899b16beafe3b75fc0992660a1"

PIP_CELL = textwrap.dedent(
    f"""\
    # @title Установка зависимостей (фиксированные версии)
    import subprocess
    import sys
    pkgs = [
        "torch==2.5.1",
        "numpy==1.26.4",
        "pandas==2.2.3",
        "scikit-learn==1.5.2",
        "scipy==1.14.1",
        "matplotlib==3.9.2",
        "tqdm==4.67.1",
        "transformers==4.46.3",
        "huggingface-hub==0.26.2",
        "papermill==2.6.0",
        f"git+https://github.com/moment-timeseries-foundation-model/moment.git@{MOMENT_COMMIT}",
    ]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])
    """
)

IMPORTS_CELL = textwrap.dedent(
    """\
    # @title Импорты (единственная ячейка с import)
    from __future__ import annotations

    import hashlib
    import json
    import os
    import re
    import sys
    import time
    import urllib.request
    import zipfile
    from contextlib import contextmanager
    from dataclasses import dataclass
    from datetime import datetime, timezone
    from pathlib import Path
    from typing import Any, Callable, Dict, Iterator, List, Literal, Union

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.metrics import f1_score, precision_recall_curve, roc_curve
    from sklearn.preprocessing import StandardScaler

    pd.set_option("display.max_rows", None)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)

    try:
        import google.colab  # noqa: F401
        IN_COLAB = True
    except ImportError:
        IN_COLAB = False
    """
)


def _constants_cell(cfg: dict, manifest: list[dict]) -> str:
    cfg_json = json.dumps(cfg, ensure_ascii=False, indent=2)
    man_json = json.dumps(manifest, ensure_ascii=False, indent=2)
    return textwrap.dedent(
        f"""\
        # @title Константы, конфиг и каталог данных
        NOTEBOOK_ROOT = Path.cwd()
        DATA_DIR = Path(os.environ.get("STANDALONE_DATA_DIR", "./data_ucr")).resolve()
        UCR_DATA_DIR = DATA_DIR / "ucr_anomaly"
        MOMENT_OUT_PATH = (
            DATA_DIR / "moment_tutorial" / "198_UCR_Anomaly_tiltAPB2_50000_124159_124985.out"
        )
        CHECKPOINT_DIR = DATA_DIR / "checkpoints"
        NOTEBOOK_SCRATCH = DATA_DIR / "_scratch"
        UCR_MANIFEST_PATH = DATA_DIR / "manifest.json"
        DRY_RUN = bool(os.environ.get("STANDALONE_DRY_RUN", "1") not in ("0", "false", "False"))
        FORCE_MANUAL_DATA = os.environ.get("STANDALONE_FORCE_MANUAL", "0") in ("1", "true", "True")
        SKIP_NETWORK = os.environ.get("STANDALONE_SKIP_NETWORK", "0") in ("1", "true", "True")

        UCR_MANIFEST = json.loads({man_json!r})
        CONFIG = json.loads({cfg_json!r})
        MOMENT_COMMIT = "{MOMENT_COMMIT}"
        OUT_FILE_SHA256 = "{OUT_SHA}"

        SEQ_LEN = 512
        PATCH_LEN = 8
        STRIDE_FIT = 128
        STRIDE_EVAL = 512
        MAIN_SERIES_ID = 198
        MAIN_FIT_END = 40_000
        MAIN_VAL_END = 50_000
        PANEL_SERIES_IDS = [198, 199, 152, 167, 195, 182, 209, 163]
        VAL_FRAC_MAIN = 0.2
        SEED = 42

        NOTEBOOK_ARTIFACTS: dict[str, object] = {{}}

        def show_df(df: pd.DataFrame, title: str = "") -> None:
            \"\"\"Печатает DataFrame целиком.\"\"\"
            if title:
                print(title)
            print(df.to_string(index=False))

        def config_for_hash(config: dict[str, Any]) -> dict[str, Any]:
            \"\"\"Словарь для хэша без поля config_sha256.\"\"\"
            return {{k: v for k, v in config.items() if k != "config_sha256"}}

        def config_sha256(config: dict[str, Any]) -> str:
            \"\"\"sha256 канонического JSON конфигурации.\"\"\"
            payload = json.dumps(
                config_for_hash(config), sort_keys=True, ensure_ascii=False
            )
            return hashlib.sha256(payload.encode("utf-8")).hexdigest()

        def verify_config_sha256(config: dict[str, Any]) -> str:
            \"\"\"Проверяет config_sha256 и возвращает хэш.\"\"\"
            stored = config.get("config_sha256")
            computed = config_sha256(config)
            if stored is not None and stored != computed:
                raise ValueError(
                    f"config_sha256 не совпадает: {{stored}} vs {{computed}}"
                )
            return computed

        SHA_START = verify_config_sha256(CONFIG)
        print("config_sha256 (начало):", SHA_START)
        DEVICE = "cuda" if torch.cuda.is_available() and not DRY_RUN else "cpu"
        print("DRY_RUN:", DRY_RUN, "DEVICE:", DEVICE)
        """
    )


def _patch_bundle(text: str) -> str:
    """Дополнительные подстановки для автономного runtime."""
    text = text.replace("results/", "каталога результатов ")
    text = text.replace("каталога результатов /", "памяти ")
    text = text.replace(
        "def _load_manifest() -> dict[int, dict]:",
        "def _load_manifest_file() -> dict[int, dict]:",
    )
    extra = """

def _load_manifest() -> dict[int, dict]:
    \"\"\"Манифест из константы UCR_MANIFEST ноутбука.\"\"\"
    return {int(r["id"]): r for r in UCR_MANIFEST}


def flush_append(path=None) -> None:
    \"\"\"Накопление timing в памяти без CSV на диске.\"\"\"
    df = dataframe()
    if df.empty:
        return
    prev = NOTEBOOK_ARTIFACTS.get("timing_ops")
    if prev is None:
        NOTEBOOK_ARTIFACTS["timing_ops"] = df.copy()
    else:
        NOTEBOOK_ARTIFACTS["timing_ops"] = pd.concat(
            [prev, df], ignore_index=True
        )


def _write_group_csv(results_dir, group: str, rows: list) -> None:
    \"\"\"Сохраняет extended-группу в NOTEBOOK_ARTIFACTS.\"\"\"
    NOTEBOOK_ARTIFACTS[f"extended_{group}"] = pd.DataFrame(rows)


def plot_ft_history(csv_path=None):
    \"\"\"Кривые FT из памяти прогона.\"\"\"
    hist = NOTEBOOK_ARTIFACTS.get("ft_history")
    if hist is None:
        print("Нет ft_history — сначала выполните прогон.")
        return
    df = hist if isinstance(hist, pd.DataFrame) else pd.DataFrame(hist)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(df["epoch"], df["train_loss"], label="train")
    ax[1].plot(df["epoch"], df["val_mse"], label="val_mse")
    ax[0].set_title("train_loss")
    ax[1].set_title("val_mse")
    ax[0].legend()
    ax[1].legend()
"""
    if "def plot_ft_history(" in text and "NOTEBOOK_ARTIFACTS.get(\"ft_history\")" not in text:
        # notebook_viz: skip original plot_ft_history by renaming in load - hack append override at end
        text += extra
    else:
        text += extra
    return text


def _data_cell_body() -> str:
    raw = (ROOT / "scripts" / "standalone_data_cell.py").read_text(encoding="utf-8")
  # drop first line comment
    lines = raw.splitlines()
    if lines[0].startswith("#"):
        lines = lines[1:]
    return "\n".join(lines)


def build() -> dict:
    """Собирает автономный ноутбук."""
    cfg = notebook_config_dict()
    manifest = manifest_list()
    cells: list[dict] = []

    cells.append(
        md_cell(
            "# Обнаружение аномалий в UCR Anomaly Archive с MOMENT\n\n"
            "Автономный ноутбук: данные скачиваются в эту среду, вычисления и "
            "таблицы держим в памяти между разделами."
        )
    )
    cells.append(code_cell(PIP_CELL))
    cells.append(code_cell(IMPORTS_CELL))
    cells.append(code_cell(_constants_cell(cfg, manifest)))

    cells.append(
        md_cell(
            "### Загрузка данных\n\n"
            "Восемь официальных `.txt` UCR и `.out` туториала MOMENT: автозагрузка "
            "с повторами, ручной резерв через upload в Colab или копирование в "
            "`DATA_DIR`, кэш по sha256."
        )
    )
    cells.append(code_cell("# @title Загрузка UCR и .out\n" + _data_cell_body()))

    cells.append(md_cell(S1_INTRO))
    s1_lib = _patch_bundle(
        bundle_block(
            [
                "repro",
                "preprocess",
                "series_period",
                "ucr",
                "pipeline_main",
                "notebook_viz",
            ]
        )
    )
    cells.append(
        code_cell(
            "# @title §1 — библиотека EDA (встроенный код)\n" + s1_lib
        )
    )
    cells.append(
        code_cell(
            "# @title Таблица EDA по 8 рядам\n"
            "from src_standin import noop\n"
        )
    )
    # fix - remove bad cell, use real calls
    cells.pop()
    cells.append(
        code_cell(
            "# @title Таблица EDA по 8 рядам\n"
            'show_df(eda_panel_summary_table(), "Сводка рядов UCR")'
        )
    )
    cells.append(
        code_cell(
            "# @title Качество данных на fit\n"
            'show_df(eda_data_quality_table(), "Качество данных")'
        )
    )
    cells.append(
        code_cell(
            "# @title График ряда 198\n"
            "ctx = prepare_series_context(198, main_series=True)\n"
            "plot_series_198_splits(ctx['values'], ctx['labels'], ctx['series'].anomaly)\n"
            "plt.show()"
        )
    )
    cells.append(md_cell(S1_CONCLUSIONS))

    cells.append(md_cell(S2_INTRO))
    s2_lib = _patch_bundle(
        bundle_block(
            [
                "windows",
                "scores",
                "event_metrics",
                "metrics",
                "synthetic",
                "moment_model",
                "protocol_checkpoint",
            ]
        )
    )
    cells.append(
        code_cell("# @title §2 — окна и контрольная точка (код)\n" + s2_lib)
    )
    cells.append(
        code_cell(
            "# @title Контрольная точка (4 варианта)\n"
            "control_randomness(CONFIG['seed'])\n"
            'df_proto = run_protocol_checkpoints("large", DEVICE, 32, CONFIG["seed"], dry_run=DRY_RUN)\n'
            'show_df(df_proto, "Контрольная точка")'
        )
    )
    cells.append(
        code_cell(
            "# @title Формы окон 198\n"
            'show_df(window_tensor_summary_198(), "Тензоры окон")'
        )
    )
    cells.append(md_cell(S2_CONCLUSIONS))

    cells.append(
        md_cell(
            "## §3–§8 — полный прогон в памяти\n\n"
            "Один вызов pipeline: бейзлайны, MOMENT ZS/FT, панель, Holm, §7. "
            "Результаты — в `NOTEBOOK_ARTIFACTS`."
        )
    )
    pipe_core = bundle_block(
        [
            "timing",
            "baselines",
            "extended_compare",
            "moment_interleaved",
            "statistics",
            "section7",
            "section7_auxiliary",
        ]
    )
    pipe_lib = _patch_bundle(
        pipe_core
        + "\n\n"
        + strip_src_imports(
            (ROOT / "scripts" / "notebook_standalone_pipeline.py").read_text(
                encoding="utf-8"
            )
        )
    )
    cells.append(code_cell("# @title §3–§8 — библиотека прогона\n" + pipe_lib))
    cells.append(
        code_cell(
            "# @title Полный прогон эксперимента\n"
            "control_randomness(CONFIG['seed'])\n"
            "NOTEBOOK_ARTIFACTS.clear()\n"
            "run_notebook_pipeline(CONFIG, dry_run=DRY_RUN)\n"
            "SHA_END = verify_config_sha256(CONFIG)\n"
            'print("config_sha256 (конец):", SHA_END)'
        )
    )

    # Display cells §3-8 simplified
    cells.append(md_cell("## 3. Бейзлайны B0–B2"))
    cells.append(
        code_cell(
            "# @title Метрики бейзлайнов\n"
            'show_df(NOTEBOOK_ARTIFACTS["metrics_main"])\n'
            'show_df(NOTEBOOK_ARTIFACTS["bb_selection_val"], "BB val")'
        )
    )
    cells.append(md_cell("## 6. Панель и значимость"))
    cells.append(
        code_cell(
            "# @title Панель AUC-PR\n"
            'show_df(NOTEBOOK_ARTIFACTS["metrics_panel"])\n'
            'show_df(NOTEBOOK_ARTIFACTS["significance"])\n'
            "plot_panel_aucpr_bars(NOTEBOOK_ARTIFACTS['metrics_panel'])\n"
            "plt.show()"
        )
    )

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11.0"},
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
        },
        "cells": cells,
    }


def main() -> int:
    """Записывает standalone ipynb."""
    nb = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Wrote", OUT, "cells:", len(nb["cells"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())