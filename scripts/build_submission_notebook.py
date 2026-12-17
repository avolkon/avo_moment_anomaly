#!/usr/bin/env python3
"""Сборка notebooks/avo_moment_anomaly_UCR.ipynb из шаблонов ячеек."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "avo_moment_anomaly_UCR.ipynb"
BRANCH = "cursor/stage-a-src-and-scripts-de65"

SETUP_CODE = r'''# @title Настройка окружения и импорты
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

try:
    import google.colab  # noqa: F401

    IN_COLAB = True
except ImportError:
    IN_COLAB = False
REPO = "avolkon/avo_moment_anomaly"
BRANCH = "''' + BRANCH + r'''"
ROOT = Path.cwd()

if IN_COLAB:
    if not (ROOT / "src").is_dir():
        if (ROOT / "avo_moment_anomaly").is_dir():
            os.chdir("avo_moment_anomaly")
            ROOT = Path.cwd()
        else:
            subprocess.check_call([
                "git", "clone", "-b", BRANCH,
                f"https://github.com/{REPO}.git",
            ])
            os.chdir("avo_moment_anomaly")
            ROOT = Path.cwd()
    else:
        subprocess.check_call(["git", "fetch", "origin", BRANCH], cwd=ROOT)
        subprocess.check_call(["git", "checkout", BRANCH], cwd=ROOT)
        subprocess.check_call(["git", "pull", "origin", BRANCH], cwd=ROOT)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"])

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import RESULTS_DIR, verify_config_sha256
from src.notebook_viz import (
    eda_panel_summary_table,
    notebook_demo_plots_cpu,
    plot_baseline_scores_test,
    plot_ft_history,
    plot_panel_aucpr_bars,
    plot_reconstruction_windows,
    plot_series_198_splits,
    plot_working_point_scores,
)
from src.pipeline_full import load_run_config, run_full_pipeline
from src.pipeline_main import prepare_series_context
from src.protocol_checkpoint import run_protocol_checkpoints
from src.repro import control_randomness, print_versions
from src.baselines import compute_baseline_scores
from src.scores import threshold_from_val
from src.moment_model import load_moment_model, reconstruct_part
from src.scores import score_from_recon
from src.windows import WindowDataset
from src.ucr import load_ucr_series, make_splits


def show_df(df: pd.DataFrame, title: str = "") -> None:
    """Печатает таблицу целиком с опциональным заголовком."""
    if title:
        print(title)
    print(df.to_string(index=False))


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
control_randomness(42)
print_versions()
print("DEVICE:", DEVICE)
CONFIG_PATH = RESULTS_DIR / "run_config.json"
CONFIG = load_run_config(CONFIG_PATH)
SHA_START = verify_config_sha256(CONFIG)
print("config_sha256 (начало):", SHA_START)
'''


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().split("\n")],
    }


def code_cell(text: str) -> dict:
    lines = text.strip("\n").split("\n")
    return {
        "cell_type": "code",
        "metadata": {},
        "source": [ln + "\n" for ln in lines],
        "outputs": [],
        "execution_count": None,
    }


def build() -> dict:
    cells = []

    cells.append(md_cell(
        "# Обнаружение аномалий в UCR Anomaly Archive с MOMENT\n\n"
        "Мы анализируем восемь рядов архива UCR в едином протоколе: бейзлайны, "
        "zero-shot и дообученная головка MOMENT-large, панель из восьми рядов и "
        "расширенный выбор рабочей точки по score и порогу."
    ))

    # --- Раздел 1 ---
    cells.append(md_cell(
        "## 1. EDA и постановка задачи\n\n"
        "Мы фиксируем восемь рядов из манифеста, проверяем sha256 и описываем "
        "разбиение fit / val / test без утечек: для ряда 198 это 0–40 000 / "
        "40 000–50 000 / 50 000–конец; для панели val — последние 20 % train-префикса."
    ))
    cells.append(code_cell(
        "# @title Таблица EDA по 8 рядам\n"
        "eda_df = eda_panel_summary_table()\n"
        "show_df(eda_df, \"Сводка рядов UCR\")"
    ))
    cells.append(code_cell(
        "# @title Визуализация ряда 198\n"
        "ctx = prepare_series_context(198, main_series=True)\n"
        "plot_series_198_splits(ctx['values'], ctx['labels'], ctx['series'].anomaly)\n"
        "plt.show()"
    ))
    cells.append(md_cell(
        "**Вывод (раздел 1).** Мы видим, что доля аномалий мала (около 1 % на тесте у "
        "198), а оценённые периоды колеблются по доменам; дальше мы не смешиваем "
        "fit и test при нормализации и порогах."
    ))

    # --- Раздел 2 ---
    cells.append(md_cell(
        "## 2. Окна 512 и контрольная точка\n\n"
        "Мы воспроизводим справочную таблицу протокола: опубликованный ориентир "
        "0,968910 относится к `.out` с `header=0` (как в загрузчике momentfm — "
        "теряется первая строка). При чтении `.out` с `header=None` и на официальном "
        "`.txt` значения совпадают (`max|diff|=0`), но adjusted best F1 на txt "
        "≈ 0,922, тогда как на сдвинутом `.out` — ≈ 0,969; AUC-PR при этом почти "
        "не меняется (≈ 0,014)."
    ))
    cells.append(code_cell(
        "# @title Контрольная точка (4 варианта)\n"
        "df_proto = run_protocol_checkpoints(\n"
        "    model_size=\"large\", device=DEVICE, batch_size=32, seed=42,\n"
        ")\n"
        "show_df(df_proto, \"protocol_checkpoint.csv\")"
    ))
    cells.append(md_cell(
        "**Вывод (раздел 2).** Мы считаем adjusted best F1 хрупкой оракульной "
        "метрикой при сдвиге разметки на одну точку, поэтому в статистике опираемся "
        "на AUC-PR по панели, а сдачу ведём по корректному txt."
    ))

    # --- Полный прогон ---
    cells.append(md_cell(
        "## Запуск полного эксперимента\n\n"
        "Мы выполняем единый прогон по зафиксированному конфигу (окна stride 512, "
        "linear probing, 15 эпох на 198 и 10 на панели); ниже разделы 3–8 "
        "опираются на артефакты в `results/`."
    ))
    cells.append(code_cell(
        "# @title Полный прогон (GPU)\n"
        "CONFIG = load_run_config(CONFIG_PATH)\n"
        "artifacts = run_full_pipeline(CONFIG, dry_run=False)\n"
        "SHA_END = verify_config_sha256(CONFIG)\n"
        "print(\"config_sha256 (конец):\", SHA_END)"
    ))

    # --- 3 ---
    cells.append(md_cell("## 3. Бейзлайны B0–B2\n\nМы сравниваем z-score, скользящее среднее и Isolation Forest; BB = B2 по val с синтетической вставкой."))
    cells.append(code_cell(
        "# @title Метрики бейзлайнов и выбор BB\n"
        "show_df(pd.read_csv(RESULTS_DIR / \"metrics_main.csv\"))\n"
        "show_df(pd.read_csv(RESULTS_DIR / \"bb_selection_val.csv\"), \"Выбор на val\")"
    ))
    cells.append(code_cell(
        "# @title Скор лучшего бейзлайна на тесте\n"
        "ctx = prepare_series_context(198, main_series=True)\n"
        "bb = CONFIG.get(\"best_baseline\", \"B2_isolation_forest\")\n"
        "scores = compute_baseline_scores(bb, ctx[\"values\"], ctx[\"splits\"][\"fit\"])\n"
        "tau = threshold_from_val(scores[ctx[\"splits\"][\"val\"]], \"max\")\n"
        "plot_baseline_scores_test(\n"
        "    ctx[\"values\"], scores[ctx[\"splits\"][\"test\"]], ctx[\"splits\"][\"test\"],\n"
        "    ctx[\"series\"].anomaly, tau, f\"Бейзлайн {bb}\",\n"
        ")\n"
        "plt.show()"
    ))

    # --- 4 ---
    cells.append(md_cell("## 4. Zero-shot MOMENT-large\n\nМы оцениваем реконструкцию без дообучения и строим обязательные панели окон."))
    cells.append(code_cell(
        "# @title Метрики zero-shot\n"
        "main = pd.read_csv(RESULTS_DIR / \"metrics_main.csv\")\n"
        "show_df(main[main[\"method\"]==\"MOMENT_large_zero_shot\"])"
    ))
    cells.append(code_cell(
        "# @title Панели реконструкции (ZS)\n"
        "ctx = prepare_series_context(198, main_series=True)\n"
        "model_zs = load_moment_model(\"large\", finetune=False, device=DEVICE)\n"
        "a0, _ = ctx[\"series\"].anomaly\n"
        "starts = [a0 - 1024, a0 - 256, a0, a0 + 256]\n"
        "plot_reconstruction_windows(\n"
        "    model_zs, ctx[\"values\"], ctx[\"labels\"], ctx[\"splits\"][\"test\"],\n"
        "    DEVICE, starts,\n"
        ")\n"
        "plt.show()"
    ))

    # --- 5 ---
    cells.append(md_cell("## 5. Fine-tuning (linear probing)\n\nМы дообучаем только голову реконструкции и сравниваем с zero-shot."))
    cells.append(code_cell(
        "# @title Кривые обучения\n"
        "plot_ft_history()\n"
        "plt.show()"
    ))
    cells.append(code_cell(
        "# @title ZS vs FT на ряде 198\n"
        "main = pd.read_csv(RESULTS_DIR / \"metrics_main.csv\")\n"
        "show_df(main[main[\"method\"].str.contains(\"MOMENT\")])"
    ))

    # --- 6 ---
    cells.append(md_cell(
        "## 6. Панель и значимость\n\n"
        "По панели из восьми рядов (Holm m=2 по AUC-PR) мы не подтверждаем преимущество "
        "FT над ZS (Δ=+0,000612, p=0,3125, p_holm=0,625) и над BB (Δ=−0,0749, p_holm=0,625); "
        "ряд 163 даёт большой вклад в BB, LOO это иллюстрирует."
    ))
    cells.append(code_cell(
        "# @title Панель и significance\n"
        "show_df(pd.read_csv(RESULTS_DIR / \"metrics_panel.csv\"))\n"
        "show_df(pd.read_csv(RESULTS_DIR / \"significance.csv\"))\n"
        "show_df(pd.read_csv(RESULTS_DIR / \"sensitivity_loo.csv\"))\n"
        "plot_panel_aucpr_bars(pd.read_csv(RESULTS_DIR / \"metrics_panel.csv\"))\n"
        "plt.show()"
    ))

    # --- 7 ---
    cells.append(md_cell(
        "## 7. Расширенный анализ и рабочая точка\n\n"
        "Первичный выбор пары score×порог — по F1 на val с синтетикой (seed 42); "
        "рабочая точка на тесте: FT `window_mse` + `mean3std`, ZS `window_mse` + `q99`. "
        "Остальные девять групп — вспомогательные (вне Holm и вне выбора BB)."
    ))
    cells.append(code_cell(
        "# @title Сетка score×порог и рабочая точка\n"
        "show_df(pd.read_csv(RESULTS_DIR / \"extended_selected.csv\"))\n"
        "show_df(pd.read_csv(RESULTS_DIR / \"working_point.csv\"))\n"
        "show_df(pd.read_csv(RESULTS_DIR / \"extended_auxiliary.csv\"))"
    ))
    cells.append(code_cell(
        "# @title Вспомогательные группы (extended_*.csv)\n"
        "for p in sorted(RESULTS_DIR.glob(\"extended_*.csv\")):\n"
        "    print(\"\\n\", p.name)\n"
        "    show_df(pd.read_csv(p))"
    ))
    cells.append(md_cell(
        "**Вывод (раздел 7).** На тесте 198 рабочая точка `window_mse` заметно "
        "обгоняет SE с val-max (FT AUC-PR ≈ 0,44 против ≈ 0,02 у базового SE); "
        "сглаживание с периодом 240 и VUS дают промежуточную картину, discord "
        "остаётся слабым справочным ориентиром."
    ))

    # --- 8 ---
    cells.append(md_cell(
        "## 8. Итоги и ограничения\n\n"
        "На панели мы **не** подтверждаем первичную гипотезу о стабильном выигрыше FT "
        "по AUC-PR, при этом на ряде 198 рабочая точка `window_mse` даёт сильный "
        "практический сигнал (FT: P=0,34, R=0,72, UCR hit=1). Мы осознанно не "
        "применяем даунсэмплинг ×10 в основном протоколе (в статье MOMENT он есть только "
        "как справка). Возможно пересечение предобучения MOMENT с UCR через TSB-UAD; "
        "для собственной модели на промышленных рядах мы рекомендуем опираться на "
        "AUC-PR и устойчивые score (оконный MSE), а adjusted best F1 использовать "
        "только с оговоркой об оракульности."
    ))
    cells.append(code_cell(
        "# @title Время прогона и config_sha256\n"
        "with open(RESULTS_DIR / \"run_budget_summary.json\", encoding=\"utf-8\") as fh:\n"
        "    budget = json.load(fh)\n"
        "print(json.dumps(budget, indent=2, ensure_ascii=False))\n"
        "with open(RESULTS_DIR / \"run_manifest.json\", encoding=\"utf-8\") as fh:\n"
        "    manifest = json.load(fh)\n"
        "print(\"git_commit:\", manifest.get(\"git_commit\"))\n"
        "print(\"config_sha256:\", manifest.get(\"config_sha256\"))"
    ))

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
    first_code = nb["cells"][1] if nb["cells"][0]["cell_type"] == "markdown" else None
    # insert setup as second cell after title
    setup = code_cell(SETUP_CODE)
    nb["cells"].insert(1, setup)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Wrote", OUT, "cells:", len(nb["cells"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())