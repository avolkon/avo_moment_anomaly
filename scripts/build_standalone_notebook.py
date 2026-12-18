#!/usr/bin/env python3
# flake8: noqa: E501
"""Генерация notebooks/avo_moment_anomaly_UCR_standalone.ipynb."""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_submission_notebook import code_cell, md_cell  # noqa: E402
from scripts.standalone_codegen import (  # noqa: E402
    extract_definitions,
    iter_src_chunks,
    iter_text_chunks,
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
MAX_CELL_LINES = 120
TEXT_PENDING = "<!-- TEXT_PENDING -->"


def _pending_section(title: str) -> dict:
    return md_cell(f"{title}\n\n{TEXT_PENDING}")


def _patch_bundle(text: str) -> str:
    text = text.replace("results/", "")
    text = text.replace("PROJECT_ROOT", "NOTEBOOK_ROOT")
    return text


def _append_chunks(
    cells: list,
    modules: list[str],
    section: str,
    why: dict[str, str],
) -> None:
    for mod in modules:
        for part_title, code in iter_src_chunks(mod, MAX_CELL_LINES):
            desc = why.get(mod, f"Код модуля {mod} для {section}.")
            cells.append(md_cell(f"**{section}** — {desc}\n\nФрагмент: `{part_title}`."))
            title = f"# @title {section}: {mod} — {part_title[:50]}\n"
            cells.append(
                code_cell(title + _patch_bundle(code))
            )


def _helpers_cell_without_timing() -> str:
    enrich = strip_src_imports(
        """
def enrich_working_point_section7(results_dir, selected_rows):
    '''Добавляет выбранную рабочую точку раздела 7 в working_point.'''
    # Память вместо CSV: обогащаем NOTEBOOK_ARTIFACTS для автономного ноутбука.
    wp = NOTEBOOK_ARTIFACTS.get("working_point")
    if wp is None or not selected_rows:
        return
    if not isinstance(wp, pd.DataFrame):
        wp = pd.DataFrame(wp)
    if "metric_role" not in wp.columns:
        wp["metric_role"] = "auxiliary"
    wp.loc[wp["variant"] == "reference_baseline_se_valmax", "metric_role"] = (
        "baseline_se_valmax_main_protocol"
    )
    extras = []
    for row in selected_rows:
        extras.append(
            {
                "variant": "section7_selected_working_point",
                "method": row.get("method"),
                "role": "working_point_section7",
                "metric_role": "primary_section7_selection",
                "score_kind": row.get("score_kind"),
                "threshold_rule": row.get("threshold_rule"),
            }
        )
    _put_frame(
        "working_point",
        pd.concat([wp, pd.DataFrame(extras)], ignore_index=True),
    )
"""
    )
    return _patch_bundle(
        enrich
        + "\n\n"
        + strip_src_imports(
            """
def flush_append(path=None) -> None:
    '''Копит timing_ops в NOTEBOOK_ARTIFACTS.'''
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

def _write_group_csv(results_dir, group, rows):
    '''Пишет extended_* в NOTEBOOK_ARTIFACTS.'''
    NOTEBOOK_ARTIFACTS[f"extended_{group}"] = pd.DataFrame(rows)

def _load_manifest() -> dict[int, dict]:
    '''Индекс строк манифеста UCR по id.'''
    return {int(r["id"]): r for r in UCR_MANIFEST}

def plot_ft_history(csv_path=None):
    '''График train_loss и val_mse из ft_history.'''
    hist = NOTEBOOK_ARTIFACTS.get("ft_history")
    if hist is None:
        print("Нет ft_history")
        return
    df = hist if isinstance(hist, pd.DataFrame) else pd.DataFrame(hist)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(df["epoch"], df["train_loss"])
    ax[1].plot(df["epoch"], df["val_mse"])
    ax[0].set_title("train_loss")
    ax[1].set_title("val_mse")
"""
        )
    )


PIP_CELL = f"""# @title Установка зависимостей
import os
import subprocess
import sys
if os.environ.get("STANDALONE_SKIP_PIP", "0") in ("1", "true"):
    print("STANDALONE_SKIP_PIP: пропуск pip")
else:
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
        (
            "git+https://github.com/moment-timeseries-foundation-model/"
            f"moment.git@{MOMENT_COMMIT}"
        ),
    ]
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", *pkgs]
    )
"""

IMPORTS_CELL = textwrap.dedent(
    """\
    # @title Импорты
    from __future__ import annotations
    import hashlib, json, os, re, sys, time, urllib.request, zipfile
    from contextlib import contextmanager
    from dataclasses import dataclass, field
    from datetime import datetime, timezone
    from pathlib import Path
    from typing import Any, Callable, Dict, List, Optional, Union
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


def _json_block(obj: object) -> str:
    """Многострочный JSON для ячейки констант (flake8 E501)."""
    return json.dumps(obj, ensure_ascii=False, indent=2)


def _constants_cell(cfg: dict, manifest: list[dict]) -> str:
    manifest_block = _json_block(manifest)
    cfg_block = _json_block(cfg)
    body = """# @title Константы и конфиг
# flake8: noqa: E501
NOTEBOOK_ROOT = Path.cwd()
DATA_DIR = Path(os.environ.get("STANDALONE_DATA_DIR", "./data_ucr")).resolve()
UCR_DATA_DIR = DATA_DIR / "ucr_anomaly"
_out_name = "198_UCR_Anomaly_tiltAPB2_50000_124159_124985.out"
MOMENT_OUT_PATH = DATA_DIR / "moment_tutorial" / _out_name
CHECKPOINT_DIR = DATA_DIR / "checkpoints"
NOTEBOOK_SCRATCH = DATA_DIR / "_scratch"
_dry = os.environ.get("STANDALONE_DRY_RUN", "1")
DRY_RUN = _dry not in ("0", "false", "False")
_fm = os.environ.get("STANDALONE_FORCE_MANUAL", "0")
FORCE_MANUAL_DATA = _fm in ("1", "true")
_sn = os.environ.get("STANDALONE_SKIP_NETWORK", "0")
SKIP_NETWORK = _sn in ("1", "true")
UCR_MANIFEST = json.loads('''
__MANIFEST_JSON__
''')
CONFIG = json.loads('''
__CONFIG_JSON__
''')
MOMENT_COMMIT = "__MOMENT_COMMIT__"
OUT_FILE_SHA256 = "__OUT_SHA__"
SEQ_LEN, STRIDE_FIT, STRIDE_EVAL = 512, 128, 512
MAIN_FIT_END, MAIN_VAL_END = 40000, 50000
VAL_FRAC_MAIN = float(CONFIG.get("panel_val_frac", 0.2))
SEED = int(CONFIG["seed"])
CHECKPOINTS_DIR = CHECKPOINT_DIR
BASELINE_ORDER = [
    "B0_zscore",
    "B1_moving_average",
    "B2_isolation_forest",
]
MOMENT_MODEL_LARGE = "AutonLab/MOMENT-1-large"
MOMENT_MODEL_SMALL = "AutonLab/MOMENT-1-small"
PATCH_LEN = 8
PANEL_SERIES_IDS = [198, 199, 152, 167, 195, 182, 209, 163]
NOTEBOOK_ARTIFACTS: dict[str, object] = {}
NB_RUN = None

def show_df(df, title=""):
    '''Печатает DataFrame целиком для отчёта в ноутбуке.'''
    if title:
        print(title)
    print(df.to_string(index=False))


def config_for_hash(c):
    '''Словарь конфига без поля config_sha256.'''
    return {k: v for k, v in c.items() if k != "config_sha256"}

def config_sha256(c):
    '''Хэш канонического JSON конфигурации.'''
    p = json.dumps(config_for_hash(c), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(p.encode()).hexdigest()

def verify_config_sha256(c):
    '''Сверяет записанный config_sha256 с пересчётом.'''
    s, h = c.get("config_sha256"), config_sha256(c)
    if s is not None and s != h:
        raise ValueError(f"config_sha256: {s} vs {h}")
    return h

SHA_START = verify_config_sha256(CONFIG)
print("config_sha256 (начало):", SHA_START)
DEVICE = "cuda" if torch.cuda.is_available() and not DRY_RUN else "cpu"
print("DRY_RUN=", DRY_RUN, "DEVICE=", DEVICE)
"""
    return (
        body.replace("__MANIFEST_JSON__", manifest_block.strip())
        .replace("__CONFIG_JSON__", cfg_block.strip())
        .replace("__MOMENT_COMMIT__", MOMENT_COMMIT)
        .replace("__OUT_SHA__", OUT_SHA)
    )


def _append_data_cells(cells: list) -> None:
    lines = (
        ROOT / "scripts" / "standalone_data_cell.py"
    ).read_text(encoding="utf-8").splitlines()
    while lines and lines[0].startswith("#"):
        lines.pop(0)
    body = "\n".join(lines)
    chunks = iter_text_chunks(body, "data", MAX_CELL_LINES)
    for idx, (part_title, code) in enumerate(chunks):
        cells.append(
            md_cell(
                "**Загрузка данных** — URL, зеркало, кэш, ручной резерв.\n\n"
                f"Фрагмент: `{part_title}`."
            )
        )
        src = code
        if idx == len(chunks) - 1:
            src += (
                "\n\nDATA_STATUS = ensure_dataset_files(\n"
                "    force_manual=FORCE_MANUAL_DATA,\n"
                "    simulate_skip_network=SKIP_NETWORK,\n"
                ")\n"
            )
        cells.append(code_cell(f"# @title data: {part_title[:45]}\n" + src))


def build() -> dict:
    cells: list[dict] = []
    cfg = notebook_config_dict()
    manifest = manifest_list()

    cells.append(
        md_cell(
            "# Обнаружение аномалий в UCR Anomaly Archive с MOMENT\n\n"
            "Автономный ноутбук: данные и вычисления без внешнего репозитория."
        )
    )
    cells.append(code_cell(PIP_CELL))
    cells.append(code_cell(IMPORTS_CELL))
    cells.append(code_cell(_constants_cell(cfg, manifest)))
    cells.append(
        md_cell(
            "### Загрузка данных\n\n"
            "Автозагрузка, зеркало, повторы; ручной резерв; кэш по sha256."
        )
    )
    _append_data_cells(cells)

    cells.append(md_cell(S1_INTRO))
    _append_chunks(
        cells,
        ["repro", "preprocess", "series_period", "ucr"],
        "§1",
        {
            "repro": "Сид и версии библиотек для воспроизводимости.",
            "preprocess": "StandardScaler только на fit.",
            "series_period": "Оценка периода ACF для EDA.",
            "ucr": "Загрузка txt и сплиты без утечек.",
        },
    )
    cells.append(md_cell("**§1** — `prepare_series_context`: стандартизация и splits."))
    cells.append(
        code_cell(
            "# @title §1: prepare_series_context\n"
            + _patch_bundle(
                extract_definitions("pipeline_main", ["prepare_series_context"])
            )
        )
    )
    for part_title, code in iter_src_chunks("notebook_viz", MAX_CELL_LINES):
        cells.append(md_cell(f"**§1** — Графики и сводные таблицы EDA (`{part_title}`)."))
        cells.append(code_cell(f"# @title §1: notebook_viz — {part_title[:40]}\n" + _patch_bundle(code)))
    cells.append(code_cell("# @title §1: EDA сводка\nshow_df(eda_panel_summary_table(), 'Сводка')"))
    cells.append(code_cell("# @title §1: качество fit\nshow_df(eda_data_quality_table(), 'Качество')"))
    cells.append(
        code_cell(
            "# @title §1: график 198\n"
            "ctx = prepare_series_context(198, main_series=True)\n"
            "plot_series_198_splits(ctx['values'], ctx['labels'], ctx['series'].anomaly)\n"
            "plt.show()"
        )
    )
    cells.append(md_cell(S1_CONCLUSIONS))

    cells.append(md_cell(S2_INTRO))
    _append_chunks(
        cells,
        ["windows", "scores", "event_metrics", "metrics", "synthetic", "moment_model", "protocol_checkpoint"],
        "§2",
        {
            "windows": "Окна 512 и склейка для MOMENT.",
            "scores": "SE и пороги с val.",
            "metrics": "AUC-PR, adj_best_f1 и evaluate_scores.",
            "moment_model": "Загрузка MOMENT и реконструкция.",
            "protocol_checkpoint": "Сверка .out и .txt.",
        },
    )
    cells.append(
        code_cell(
            "# @title §2: контрольная точка\n"
            "control_randomness(CONFIG['seed'])\n"
            "df_proto = run_protocol_checkpoints(\n"
            '    "large", DEVICE, 32, int(CONFIG["seed"]), dry_run=DRY_RUN,\n'
            ")\n"
            "show_df(df_proto)"
        )
    )
    cells.append(code_cell("# @title §2: формы окон\nshow_df(window_tensor_summary_198())"))
    cells.append(md_cell(S2_CONCLUSIONS))

    _append_chunks(
        cells,
        ["baselines", "extended_compare", "moment_interleaved", "statistics", "section7", "section7_auxiliary"],
        "lib",
        {"baselines": "B0–B2 и выбор BB.", "statistics": "Holm и Wilcoxon по панели."},
    )
    cells.append(md_cell("**Прогон** — учёт времени (timing)."))
    cells.append(
        code_cell(
            "# @title runtime: timing\n" + _patch_bundle(load_src("timing"))
        )
    )
    for part_title, code in iter_text_chunks(
        _helpers_cell_without_timing(), "runtime", MAX_CELL_LINES
    ):
        cells.append(md_cell(f"**Прогон** — хелперы (`{part_title}`)."))
        cells.append(code_cell(f"# @title runtime: {part_title[:45]}\n" + _patch_bundle(code)))
    stages = _patch_bundle(
        strip_src_imports(
            (ROOT / "scripts" / "notebook_stages.py").read_text(encoding="utf-8")
        )
    )
    for part_title, code in iter_text_chunks(stages, "notebook_stages", MAX_CELL_LINES):
        cells.append(md_cell(f"**Прогон** — этапы pipeline (`{part_title}`)."))
        cells.append(code_cell(f"# @title stages: {part_title[:40]}\n" + _patch_bundle(code)))

    # §3
    cells.append(_pending_section("## 3. Бейзлайны B0–B2"))
    cells.append(code_cell("# @title §3: прогон бейзлайнов\nnb_run_configure(CONFIG, DRY_RUN)\nnb_stage3_baselines()"))
    cells.append(code_cell(
        "# @title §3: таблицы\n"
        'show_df(NOTEBOOK_ARTIFACTS["metrics_main"])\n'
        'show_df(NOTEBOOK_ARTIFACTS["bb_selection_val"], "BB val")'
    ))
    cells.append(
        code_cell(
            "# @title §3: скор BB на test\n"
            "ctx = NB_RUN.ctx\n"
            'bb = NB_RUN.bb\n'
            'scores = compute_baseline_scores(bb, ctx["values"], ctx["splits"]["fit"])\n'
            'tau = threshold_from_val(scores[ctx["splits"]["val"]], "max")\n'
            "plot_baseline_scores_test(\n"
            "    ctx['values'], scores[ctx['splits']['test']],\n"
            "    ctx['splits']['test'], ctx['series'].anomaly, tau, bb,\n"
            ")\n"
            "plt.show()"
        )
    )
    cells.append(_pending_section("### Выводы по разделу 3"))

    cells.append(_pending_section("## 4. Zero-shot MOMENT-large"))
    cells.append(code_cell("# @title §4: zero-shot метрики\nnb_stage4_moment_zs()"))
    cells.append(
        code_cell(
            "# @title §4: строка ZS\n"
            'm = NOTEBOOK_ARTIFACTS["metrics_main"]\n'
            'show_df(m[m["method"]=="MOMENT_large_zero_shot"])'
        )
    )
    cells.append(
        code_cell(
            "# @title §4: панели реконструкции ZS\n"
            "if torch.cuda.is_available():\n"
            "    torch.cuda.empty_cache()\n"
            'ctx = NB_RUN.ctx\n'
            'a0, _ = ctx["series"].anomaly\n'
            'starts = [a0 - 1024, a0 - 256, a0, a0 + 256]\n'
            "plot_reconstruction_windows(\n"
            "    NB_RUN.model_zs, ctx['values'], ctx['labels'],\n"
            "    ctx['splits']['test'], DEVICE, starts,\n"
            ")\n"
            "plt.show()"
        )
    )
    cells.append(_pending_section("### Выводы по разделу 4"))

    cells.append(_pending_section("## 5. Fine-tuning (linear probing)"))
    cells.append(code_cell("# @title §5: fine-tune\nnb_stage5_moment_ft()"))
    cells.append(code_cell("# @title §5: кривые FT\nplot_ft_history()\nplt.show()"))
    cells.append(
        code_cell(
            "# @title §5: ZS vs FT\n"
            'mm = NOTEBOOK_ARTIFACTS["metrics_main"]\n'
            'show_df(mm[mm["method"].str.contains("MOMENT")])'
        )
    )
    cells.append(
        code_cell(
            "# @title §5: скор FT на test\n"
            "ctx = NB_RUN.ctx\n"
            "sc = NOTEBOOK_ARTIFACTS['moment_test_scores_198']\n"
            "plot_moment_scores_test(\n"
            "    ctx['values'], sc['ft_se'], ctx['splits']['test'],\n"
            "    ctx['labels'], ctx['series'].anomaly, float(sc['tau_ft']),\n"
            "    'FT SE',\n"
            ")\n"
            "plt.show()"
        )
    )
    cells.append(_pending_section("### Выводы по разделу 5"))

    cells.append(_pending_section("## 6. Панель и значимость"))
    cells.append(code_cell("# @title §6: панель и Holm\nnb_stage6_panel()"))
    cells.append(
        code_cell(
            "# @title §6: таблицы и график\n"
            'show_df(NOTEBOOK_ARTIFACTS["metrics_panel"])\n'
            'show_df(NOTEBOOK_ARTIFACTS["significance"])\n'
            'show_df(NOTEBOOK_ARTIFACTS["sensitivity_loo"])\n'
            "plot_panel_aucpr_bars(NOTEBOOK_ARTIFACTS['metrics_panel'])\n"
            "plt.show()"
        )
    )
    cells.append(_pending_section("### Выводы по разделу 6"))

    cells.append(_pending_section("## 7. Расширенный анализ и рабочая точка"))
    cells.append(code_cell("# @title §7: extended и auxiliary\nnb_stage7_extended()"))
    cells.append(
        code_cell(
            "# @title §7: сетка и working point\n"
            'keys = ("extended_selected", "working_point", "extended_auxiliary")\n'
            "for k in keys:\n"
            "    if k in NOTEBOOK_ARTIFACTS:\n"
            "        show_df(NOTEBOOK_ARTIFACTS[k], k)\n"
        )
    )
    cells.append(
        code_cell(
            "# @title §7: группы extended_*\n"
            "skip = {\n"
            '    "extended_selected", "extended_auxiliary",\n'
            '    "extended_score_threshold",\n'
            "}\n"
            "for k, v in NOTEBOOK_ARTIFACTS.items():\n"
            '    if not k.startswith("extended_") or k in skip:\n'
            "        continue\n"
            "    print(k)\n"
            "    show_df(v)\n"
        )
    )
    cells.append(_pending_section("### Выводы по разделу 7"))

    cells.append(_pending_section("## 8. Итоги, время прогона и ограничения"))
    cells.append(
        code_cell(
            "# @title §8: время и config_sha256\n"
            "nb_stage8_finalize()\n"
            "print(json.dumps(NOTEBOOK_ARTIFACTS['run_budget_summary'], indent=2))\n"
            'sha_end = NOTEBOOK_ARTIFACTS["run_manifest"]["config_sha256"]\n'
            'print("config_sha256 (конец):", sha_end)\n'
        )
    )
    cells.append(_pending_section("### Итоговые выводы и ограничения"))

    for cell in cells:
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        extra = [
            ln
            for ln in src.splitlines()
            if ln.strip().startswith("#")
            and not ln.strip().startswith("# @title")
        ]
        if extra:
            continue
        title, _, rest = src.partition("\n")
        note = "# Логика ячейки автономного пайплайна (in-notebook код).\n"
        cell["source"] = [title + "\n", note, rest]

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
        },
        "cells": cells,
    }


def main() -> int:
    nb = build()
    OUT.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    stats = []
    for i, c in enumerate(nb["cells"]):
        src = "".join(c["source"])
        title = src.split("\n", 1)[0][:60]
        stats.append((i, c["cell_type"], len(src.splitlines()), title))
    print("cells", len(stats))
    for row in stats:
        print(row)
    mx = max(x[2] for x in stats if x[1] == "code")
    print("max code lines", mx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())