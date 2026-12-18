#!/usr/bin/env python3
# flake8: noqa: E501
"""Сборка notebooks/avo_moment_anomaly_UCR.ipynb из шаблонов ячеек."""

# Генератор ноутбука: ячейки в Python; SETUP_CODE дублирует runtime Colab.
# Пересборка нужна только при изменении встроенного кода или SETUP_CODE.
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "avo_moment_anomaly_UCR.ipynb"
# Ветка прошивается в SETUP_CODE для git clone в Colab.
BRANCH = "cursor/stage-a-src-and-scripts-de65"

SETUP_CODE = (
    r'''# @title Настройка окружения и импорты
# Импорты и отображение pandas без обрезки таблиц.
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

# Широкие таблицы pandas без многоточия в Colab.
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

# Определяем среду Colab по наличию google.colab.
try:
    import google.colab  # noqa: F401
    # Флаг Colab выставляем только при успешном импорте google.colab.
    IN_COLAB = True
except ImportError:
    IN_COLAB = False
# Параметры репозитория GitHub для clone/fetch в Colab.
REPO = "avolkon/avo_moment_anomaly"
BRANCH = (
    "'''
    + BRANCH
    + r'''"
)
ROOT = Path.cwd()

# В Colab клонируем или подтягиваем ветку репозитория.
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
    # Зависимости проекта из requirements.txt (тихий pip в Colab).
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "-r",
            "requirements.txt",
        ],
    )

# Пакет src должен быть импортируем из корня репо.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Конфигурация results/ и визуализации ноутбука.
from src.config import RESULTS_DIR, verify_config_sha256
from src.notebook_viz import (
    eda_data_quality_table,
    eda_panel_summary_table,
    notebook_demo_plots_cpu,
    plot_baseline_scores_test,
    plot_ft_history,
    plot_moment_scores_test,
    plot_panel_aucpr_bars,
    plot_reconstruction_windows,
    plot_series_198_splits,
    plot_working_point_scores,
    window_tensor_summary_198,
)
# Пайплайн, протокол и воспроизводимость прогона.
from src.pipeline_full import load_run_config, run_full_pipeline
from src.pipeline_main import prepare_series_context
from src.protocol_checkpoint import run_protocol_checkpoints
from src.repro import control_randomness, print_versions
# Модель MOMENT, score и окна UCR.
from src.baselines import compute_baseline_scores
from src.scores import threshold_from_val
from src.moment_model import load_moment_model, reconstruct_part
from src.scores import score_from_recon
from src.windows import WindowDataset
from src.ucr import load_ucr_series, make_splits


# Вспомогательная печать DataFrame без обрезки строк.
def show_df(df: pd.DataFrame, title: str = "") -> None:
    """Печатает таблицу целиком с опциональным заголовком."""
    # Заголовок опционален; индексы не печатаем.
    if title:
        print(title)
    print(df.to_string(index=False))


# Устройство, сид и фиксированный run_config из results/.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
control_randomness(42)
print_versions()
print("DEVICE:", DEVICE)
CONFIG_PATH = RESULTS_DIR / "run_config.json"
CONFIG = load_run_config(CONFIG_PATH)
SHA_START = verify_config_sha256(CONFIG)
print("config_sha256 (начало):", SHA_START)
'''
)


def md_cell(text: str) -> dict:
    """Формирует словарь markdown-ячейки ноутбука."""
    # nbformat ожидает source как список строк с переводами строк.
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().split("\n")],
    }


def code_cell(text: str) -> dict:
    """Формирует словарь кодовой ячейки ноутбука."""
    # execution_count=None: ноутбук генерируется без сохранённого вывода.
    lines = text.strip("\n").split("\n")
    return {
        "cell_type": "code",
        "metadata": {},
        "source": [ln + "\n" for ln in lines],
        "outputs": [],
        "execution_count": None,
    }


def build() -> dict:
    """Собирает список ячеек сдаточного ноутбука без setup-блока."""
    # Порядок ячеек совпадает с оглавлением отчёта (разделы 1–8).
    cells = []

    cells.append(
        md_cell(
            "# Обнаружение аномалий в UCR Anomaly Archive с MOMENT\n\n"
            "Мы анализируем восемь рядов архива UCR в едином протоколе: бейзлайны, "
            "zero-shot и дообученная головка MOMENT-large, панель из восьми рядов и "
            "расширенный выбор рабочей точки по score и порогу."
        )
    )

    # --- Раздел 1 ---
    # Markdown+код: читатель видит сплиты до запуска моделей.
    cells.append(
        md_cell(
            "## 1. EDA и постановка задачи\n\n"
            "Мы фиксируем восемь рядов из манифеста, проверяем sha256 и описываем "
            "разбиение fit / val / test без утечек: для ряда 198 это 0–40 000 / "
            "40 000–50 000 / 50 000–конец; для панели val — последние 20 % train-префикса."
        )
    )
    # Первая кодовая ячейка после setup — только @title, без import.
    cells.append(
        code_cell(
            "# @title Таблица EDA по 8 рядам\n"
            "# Сводная таблица длин и долей аномалий по манифесту.\n"
            "eda_df = eda_panel_summary_table()\n"
            'show_df(eda_df, "Сводка рядов UCR")'
        )
    )
    # Ячейка ноутбука №2 в списке cells.
    cells.append(
        code_cell(
            "# @title Проверки качества данных (fit)\n"
            "# Диагностика NaN, z-хвостов и IQR только на fit-участке.\n"
            "dq_df = eda_data_quality_table()\n"
            'show_df(dq_df, "Качество данных по fit, 8 рядов")'
        )
    )
    # Ячейка ноутбука №3 в списке cells.
    cells.append(
        code_cell(
            "# @title Визуализация ряда 198\n"
            "# График ряда 198 с границами fit / val / test.\n"
            "ctx = prepare_series_context(198, main_series=True)\n"
            "plot_series_198_splits(ctx['values'], ctx['labels'], ctx['series'].anomaly)\n"
            "plt.show()"
        )
    )
    # Ячейка ноутбука №4 в списке cells.
    cells.append(
        md_cell(
            "### Выводы по разделу 1\n\n"
            "Мы рассматриваем восемь рядов из манифеста UCR (198, 199, 152, 167, 195, 182, 209, 163): "
            "длины от 29 931 до 129 489 точек. Колонка `anomaly_frac_pct` в сводке считается по всей "
            "длине ряда: на 198 это 827 из 128 767 (0,642 %), тогда как на тесте 827 из 78 767 "
            "(1,050 %); на панели доля меток на тесте обычно около 1 % и ниже. Период ACF на fit "
            "различается по доменам (на 198 около 240), поэтому мы не переносим один темпоральный "
            "масштаб на все ряды без оговорки.\n\n"
            "По fit мы не видим NaN и inf ни на одном ряду; доля соседних одинаковых значений "
            "от 2,6 % (152) до 20 % (195), доля точек с |z|>5 на fit от 0 до 1,1 %, по IQR×3 "
            "на 163 до 6,7 % — скейлер и окна дальше не опираются на явно битые хвосты. "
            "Min/max и std в таблице качества отражают масштаб домена до стандартизации.\n\n"
            "Для основного ряда 198 мы жёстко фиксируем хронологическое разбиение без утечек: "
            "fit 0–40 000, val 40 000–50 000, test с 50 000 до конца; `StandardScaler` обучается "
            "только на fit. На панели val — последние 20 % train-префикса, fit — первые 80 %, "
            "чтобы порог и файнтюнинг не видели тестовые аномалии. Sha256 из манифеста мы "
            "проверяем при загрузке, чтобы исключить подмену файлов между прогонами.\n\n"
            "Мы оставляем такую схему сплитов для всего эксперимента и далее опираемся на неё "
            "в бейзлайнах, MOMENT и статистике по панели."
        )
    )

    # --- Раздел 2 ---
    # Демо-графики CPU: ноутбук валидируется без GPU на CI.
    cells.append(
        md_cell(
            "## 2. Окна 512 и контрольная точка\n\n"
            "Мы воспроизводим справочную таблицу протокола: опубликованный ориентир "
            "0,968910 относится к `.out` с `header=0` (как в загрузчике momentfm — "
            "теряется первая строка). При чтении `.out` с `header=None` и на официальном "
            "`.txt` значения совпадают (`max|diff|=0`), но adjusted best F1 на txt "
            "≈ 0,922, тогда как на сдвинутом `.out` — ≈ 0,969; AUC-PR при этом почти "
            "не меняется (≈ 0,014)."
        )
    )
    # Ячейка ноутбука №5 в списке cells.
    cells.append(
        code_cell(
            "# @title Контрольная точка (4 варианта)\n"
            "# Четыре варианта чтения .out и официального txt.\n"
            "df_proto = run_protocol_checkpoints(\n"
            '    model_size="large", device=DEVICE, batch_size=32, seed=42,\n'
            ")\n"
            'show_df(df_proto, "protocol_checkpoint.csv")'
        )
    )
    # Ячейка ноутбука №6 в списке cells.
    cells.append(
        code_cell(
            "# @title Формы окон 198 (fit / val / test)\n"
            "# Число окон длины 512 при stride fit=128 и test=512.\n"
            'show_df(window_tensor_summary_198(), "Тензоры окон, stride 128/512")'
        )
    )
    # Ячейка ноутбука №7 в списке cells.
    cells.append(
        md_cell(
            "Мы нарезаем окна длины 512 без перекрытия на val и test (stride 512), на fit — "
            "stride 128 ради обучения головы; паддинг хвоста даёт `input_mask` с долей единиц 1,0 "
            "на всех трёх частях 198 (310 / 20 / 154 окон). Ряд стандартизуем `StandardScaler` только "
            "по fit; в MOMENT подаём тензоры `[n, 1, 512]` и маску длины 512, как в RevIN-совместимой "
            "схеме реконструкции, без даунсэмплинга полного ряда."
        )
    )
    # Ячейка ноутбука №8 в списке cells.
    cells.append(
        md_cell(
            "### Выводы по разделу 2\n\n"
            "Справочная таблица контрольной точки содержит четыре строки этого прогона: "
            "опубликованный ориентир adjusted best F1 = 0,968910; наш pipeline на `.out` с "
            "`header=0` (как в загрузчике momentfm) — 0,968910 при AUC-PR 0,01373 и AUC-ROC "
            "0,52165; на `.out` с `header=None` — 0,921870 (AUC-PR 0,01394, AUC-ROC 0,52439); "
            "на официальном `.txt` с 827 метками — 0,921957 (AUC-PR 0,01394, AUC-ROC 0,52409). "
            "Значения ряда при `header=None` и txt совпадают с `max|diff|=0`.\n\n"
            "Дефект загрузчика momentfm: `pd.read_csv` с `header=0` по умолчанию отбрасывает "
            "первую строку `.out`, сдвигает ряд и границу train на одну точку; это отдельно от "
            "расхождения разметки 826 против 827 точек внутри файла. Исходный ориентир "
            "0,9689 ± 0,03 на корректном `.txt` мы не достигаем: получаем 0,921957, при этом "
            "AUC-PR остаётся около 0,014. Сдвиг разметки на одну точку меняет adjusted best F1 "
            "почти на 0,05 при почти неизменном AUC-PR, поэтому мы трактуем её как хрупкую "
            "оракульную метрику.\n\n"
            "Мы сдаём решение по корректному txt, а в статистических выводах опираемся на "
            "AUC-PR по панели; окна длины 512 и stride 512 на val/test оставляем как в основном "
            "протоколе."
        )
    )

    # --- Полный прогон ---
    # Одна ячейка run_full_pipeline как в Colab (GPU), dry_run только в CLI.
    cells.append(
        md_cell(
            "## Запуск полного эксперимента\n\n"
            "Мы выполняем единый прогон по зафиксированному конфигу (окна stride 512, "
            "linear probing, 15 эпох на 198 и 10 на панели); ниже разделы 3–8 "
            "опираются на артефакты в `results/`."
        )
    )
    # Ячейка ноутбука №9 в списке cells.
    cells.append(
        code_cell(
            "# @title Полный прогон (GPU)\n"
            "# Единый pipeline; хеш конфига до и после для воспроизводимости.\n"
            "CONFIG = load_run_config(CONFIG_PATH)\n"
            "# Долгий GPU-прогон: артефакты пишутся в results/.\n"
            "artifacts = run_full_pipeline(CONFIG, dry_run=False)\n"
            "SHA_END = verify_config_sha256(CONFIG)\n"
            'print("config_sha256 (конец):", SHA_END)'
        )
    )

    # --- 3 ---
    # Бейзлайны и панель: таблицы из results/ после прогона.
    # Ячейка ноутбука №10 в списке cells.
    cells.append(
        md_cell(
            "## 3. Бейзлайны B0–B2\n\nМы сравниваем z-score, скользящее среднее и Isolation Forest; BB = B2 по val с синтетической вставкой."
        )
    )
    # Ячейка ноутбука №11 в списке cells.
    cells.append(
        code_cell(
            "# @title Метрики бейзлайнов и выбор BB\n"
            "# Таблицы метрик B0–B2 и выбора лучшего бейзлайна на val.\n"
            'show_df(pd.read_csv(RESULTS_DIR / "metrics_main.csv"))\n'
            'show_df(pd.read_csv(RESULTS_DIR / "bb_selection_val.csv"), "Выбор на val")'
        )
    )
    # Ячейка ноутбука №12 в списке cells.
    cells.append(
        code_cell(
            "# @title Скор лучшего бейзлайна на тесте\n"
            "# Порог τ с val-max и график скора BB на тесте 198.\n"
            "ctx = prepare_series_context(198, main_series=True)\n"
            'bb = CONFIG.get("best_baseline", "B2_isolation_forest")\n'
            'scores = compute_baseline_scores(bb, ctx["values"], ctx["splits"]["fit"])\n'
            "# Порог τ по max на val; график только test-участка.\n"
            'tau = threshold_from_val(scores[ctx["splits"]["val"]], "max")\n'
            "plot_baseline_scores_test(\n"
            '    ctx["values"], scores[ctx["splits"]["test"]], ctx["splits"]["test"],\n'
            '    ctx["series"].anomaly, tau, f"Бейзлайн {bb}",\n'
            ")\n"
            "plt.show()"
        )
    )
    # Ячейка ноутбука №13 в списке cells.
    cells.append(
        md_cell(
            "### Выводы по разделу 3\n\n"
            "На ряде 198 в тесте мы получаем AUC-PR: B0 (z-score) 0,011465, B1 (скользящее "
            "среднее) 0,016056, B2 (Isolation Forest) 0,030663. Выбор лучшего бейзлайна на "
            "validation с синтетической вставкой (seed 42) даёт AUC-PR на val: B2 0,4159 против "
            "B0 0,0815 и B1 0,0812, поэтому мы фиксируем BB = B2 Isolation Forest для сравнений "
            "FT vs BB в семействе Холма.\n\n"
            "На графике скора B2 на тесте мы видим редкие всплески относительно порога τ с val; "
            "из-за сильного дисбаланса классов высокий AUC-PR на синтетическом val не переносится "
            "в столь же высокий AUC-PR на длинном тесте с одной реальной аномалией. Тем не менее "
            "B2 даёт наглядный непараметрический ориентир без нейросети.\n\n"
            "Мы оставляем B2 как единственного представителя классических бейзлайнов в панельной "
            "статистике и не подстраиваем порог под тест."
        )
    )

    # --- 4 ---
    # MOMENT: реконструкции окон и кривые score на test 198.
    # Ячейка ноутбука №14 в списке cells.
    cells.append(
        md_cell(
            "## 4. Zero-shot MOMENT-large\n\nМы оцениваем реконструкцию без дообучения и строим обязательные панели окон."
        )
    )
    # Ячейка ноутбука №15 в списке cells.
    cells.append(
        code_cell(
            "# @title Метрики zero-shot\n"
            "# Строка metrics_main для MOMENT_large_zero_shot.\n"
            'main = pd.read_csv(RESULTS_DIR / "metrics_main.csv")\n'
            'show_df(main[main["method"]=="MOMENT_large_zero_shot"])'
        )
    )
    # Ячейка ноутбука №16 в списке cells.
    cells.append(
        code_cell(
            "# @title Панели реконструкции (ZS)\n"
            "# Окна вокруг размеченной аномалии, zero-shot без дообучения.\n"
            "ctx = prepare_series_context(198, main_series=True)\n"
            "# Освобождаем VRAM перед загрузкой large на GPU.\n"
            "if torch.cuda.is_available():\n"
            "    torch.cuda.empty_cache()\n"
            'model_zs = load_moment_model("large", finetune=False, device=DEVICE)\n'
            'a0, _ = ctx["series"].anomaly\n'
            "# Четыре смещения окна вокруг начала размеченной аномалии.\n"
            "starts = [a0 - 1024, a0 - 256, a0, a0 + 256]\n"
            "plot_reconstruction_windows(\n"
            '    model_zs, ctx["values"], ctx["labels"], ctx["splits"]["test"],\n'
            "    DEVICE, starts,\n"
            ")\n"
            "plt.show()\n"
            "# Снимаем ссылку на модель и снова чистим кэш CUDA.\n"
            "del model_zs\n"
            "if torch.cuda.is_available():\n"
            "    torch.cuda.empty_cache()"
        )
    )
    # Ячейка ноутбука №17 в списке cells.
    cells.append(
        md_cell(
            "### Выводы по разделу 4\n\n"
            "Zero-shot MOMENT-large на тесте 198 даёт AUC-PR 0,013938, AUC-ROC 0,5241 и "
            "adjusted best F1 0,9220 при пороге по максимуму score на val. Порогонезависимые "
            "кривые слабо отделяют единственную длинную аномалию на фоне 78 767 точек, а "
            "оракульная adjusted best F1 остаётся высокой за счёт подбора порога по всему тесту.\n\n"
            "На панелях окон мы видим, что реконструкция в нормальных участках близка к ряду, "
            "тогда как точечная ошибка SE шумная: отдельные ложные пики возникают без "
            "согласованного сегмента в метках. Это объясняет, почему простой порог по SE на val "
            "даёт мало срабатываний на тесте и низкий recall при консервативном τ.\n\n"
            "Мы сохраняем ZS как базовую линию MOMENT без дообучения и дальше сравниваем с "
            "дообученной головой при том же stride 512 и без даунсэмплинга."
        )
    )

    # --- 5 ---
    # Рабочая точка и extended: читает working_point/extended_selected.
    # Ячейка ноутбука №18 в списке cells.
    cells.append(
        md_cell(
            "## 5. Fine-tuning (linear probing)\n\nМы дообучаем только голову реконструкции и сравниваем с zero-shot."
        )
    )
    # Ячейка ноутбука №19 в списке cells.
    cells.append(
        code_cell(
            "# @title Кривые обучения\n"
            "# train_loss и val_mse по эпохам linear probing на 198.\n"
            "plot_ft_history()\n"
            "plt.show()"
        )
    )
    # Ячейка ноутбука №20 в списке cells.
    cells.append(
        code_cell(
            "# @title ZS vs FT на ряде 198\n"
            "# Сравнение строк MOMENT zero-shot и fine-tuned в metrics_main.\n"
            'main = pd.read_csv(RESULTS_DIR / "metrics_main.csv")\n'
            'show_df(main[main["method"].str.contains("MOMENT")])'
        )
    )
    # Ячейка ноутбука №21 в списке cells.
    cells.append(
        code_cell(
            "# @title Скор FT (SE) на тесте ряда 198\n"
            "# Скор SE fine-tuned из npz и порог tau_ft с val.\n"
            "ctx = prepare_series_context(198, main_series=True)\n"
            "# Предвычисленные ft_se и tau_ft из артефакта полного прогона.\n"
            'npz = np.load(RESULTS_DIR / "moment_test_scores_198.npz")\n'
            "plot_moment_scores_test(\n"
            '    ctx["values"],\n'
            '    npz["ft_se"],\n'
            '    ctx["splits"]["test"],\n'
            '    ctx["labels"],\n'
            '    ctx["series"].anomaly,\n'
            '    float(npz["tau_ft"]),\n'
            '    "Fine-tuned MOMENT-large: SE на тесте",\n'
            ")\n"
            "plt.show()"
        )
    )
    # Ячейка ноутбука №22 в списке cells.
    cells.append(
        md_cell(
            "### Выводы по разделу 5\n\n"
            "Linear probing головы реконструкции на 198 (15 эпох) снижает train_loss с 0,1935 "
            "до 0,0992; val_mse уменьшается с 0,0327 до минимума 0,0167 на эпохе 14 и 0,0173 "
            "на эпохе 15. Мы используем чекпоинт лучшей эпохи по val-mse, не дообучая энкодер.\n\n"
            "На тесте 198 fine-tuned модель улучшает ZS по AUC-PR: 0,021134 против 0,013938, "
            "и по AUC-ROC: 0,5736 против 0,5241; adjusted best F1 FT = 0,982764. Выигрыш по "
            "порогонезависимым метрикам согласуется с лучшей реконструкцией нормальных "
            "фрагментов; на графике SE fine-tuned на тесте мы видим порог τ с val-max и закрашенную "
            "метку аномалии — ложные пики score вне размеченного сегмента остаются заметными.\n\n"
            "Мы оставляем FT в панели с тем же протоколом (10 эпох на каждом ряду панели) и "
            "переносим сравнение ZS vs FT на восемь независимых рядов в следующем разделе."
        )
    )

    # --- 6 ---
    # Статистика панели: Wilcoxon/Holm из significance_panel.csv.
    # Ячейка ноутбука №23 в списке cells.
    cells.append(
        md_cell(
            "## 6. Панель и значимость\n\n"
            "По панели из восьми рядов (Holm m=2 по AUC-PR) мы не подтверждаем преимущество "
            "FT над ZS (Δ=+0,000612, p=0,3125, p_holm=0,625) и над BB (Δ=−0,0749, p_holm=0,625); "
            "ряд 163 даёт большой вклад в BB, LOO это иллюстрирует."
        )
    )
    # Ячейка ноутбука №24 в списке cells.
    cells.append(
        code_cell(
            "# @title Панель и significance\n"
            "# Панель из 8 рядов, Holm, LOO и столбчатая диаграмма AUC-PR.\n"
            'show_df(pd.read_csv(RESULTS_DIR / "metrics_panel.csv"))\n'
            'show_df(pd.read_csv(RESULTS_DIR / "significance.csv"))\n'
            'show_df(pd.read_csv(RESULTS_DIR / "sensitivity_loo.csv"))\n'
            'plot_panel_aucpr_bars(pd.read_csv(RESULTS_DIR / "metrics_panel.csv"))\n'
            "plt.show()"
        )
    )
    # Ячейка ноутбука №25 в списке cells.
    cells.append(
        md_cell(
            "### Выводы по разделу 6\n\n"
            "По панели из восьми рядов средний AUC-PR на тесте: ZS 0,011508, FT 0,012120, "
            "BB 0,087013; средний AUC-ROC: ZS 0,531936, FT 0,522153, BB 0,499754. Доминирование "
            "BB в среднем обеспечивает в основном ряд 163 (AUC-PR 0,580620), на остальных рядах "
            "BB ближе к ZS и FT. Ряд 167 заметно влияет на парное сравнение FT vs ZS в LOO.\n\n"
            "Заранее объявленное семейство Холма (m=2 по AUC-PR): FT−ZS средняя дельта +0,000612 "
            "с ДИ [−0,001191; 0,002338], p=0,3125, p_holm=0,625; FT−BB −0,074893 "
            "[−0,214421; −0,001305], p_holm=0,625. Мы не подтверждаем ни преимущество FT над ZS, "
            "ни над BB на уровне α=0,05 после поправки. LOO-таблица показывает, насколько вывод "
            "чувствителен к исключению отдельных рядов (в том числе 163 для BB).\n\n"
            "Вспомогательный бутстрэп по окнам ряда 198 при нулевом p мы записываем с верхней "
            "границей p ≤ 0,001 (двусторонняя формула, B=2000). Мы оставляем AUC-PR главной "
            "метрикой первичного вывода по панели и не меняем семейство сравнений постфактум."
        )
    )

    # --- 7 ---
    # Auxiliary §7: отдельные графики без смешения с primary выбором.
    # Ячейка ноутбука №26 в списке cells.
    cells.append(
        md_cell(
            "## 7. Расширенный анализ и рабочая точка\n\n"
            "Первичный выбор пары score×порог — по F1 на val с синтетикой (seed 42); "
            "рабочая точка на тесте: FT `window_mse` + `mean3std`, ZS `window_mse` + `q99`. "
            "Остальные девять групп — вспомогательные (вне Holm и вне выбора BB)."
        )
    )
    # Ячейка ноутбука №27 в списке cells.
    cells.append(
        code_cell(
            "# @title Сетка score×порог и рабочая точка\n"
            "# Выбор на val, рабочая точка и вспомогательные extended-строки.\n"
            'show_df(pd.read_csv(RESULTS_DIR / "extended_selected.csv"))\n'
            'show_df(pd.read_csv(RESULTS_DIR / "working_point.csv"))\n'
            'show_df(pd.read_csv(RESULTS_DIR / "extended_auxiliary.csv"))'
        )
    )
    # Ячейка ноутбука №28 в списке cells.
    cells.append(
        code_cell(
            "# @title Вспомогательные группы (extended_*.csv)\n"
            "# Печать всех CSV extended_* из каталога results.\n"
            'for p in sorted(RESULTS_DIR.glob("extended_*.csv")):\n'
            "    # Имя файла и полная таблица без обрезки pandas.\n"
            '    print("\\n", p.name)\n'
            "    show_df(pd.read_csv(p))"
        )
    )
    # Ячейка ноутбука №29 в списке cells.
    cells.append(
        md_cell(
            "### Выводы по разделу 7\n\n"
            "Первичный выбор пары score×порог в сетке (включая interleaved-4) мы делаем только "
            "по F1 на validation с синтетической вставкой (seed 42); на тесте отчитываем все "
            "комбинации без подстройки. Рабочая точка на 198: FT `window_mse` + `mean3std` "
            "(P 0,3425, R 0,7219, F1 0,4646, AUC-PR 0,4412, AUC-ROC 0,9565, UCR hit=1); "
            "ZS `window_mse` + `q99` (F1 0,2652, AUC-PR 0,1737, AUC-ROC 0,9110, UCR hit=0). "
            "Базовый SE с τ=val-max остаётся в `working_point.csv` как ориентир основного "
            "протокола; выбранная точка раздела 7 вынесена в `extended_selected.csv`.\n\n"
            "Девять вспомогательных групп (не участвуют в Holm и в выборе BB): сглаживание SE "
            "за период 240 (ZS AUC-PR 0,1315, FT 0,1909, UCR hit=1); MAD W=5120 с k из "
            "{3,5,7,9} (F1 около 0,027); event-level P/R/F1; top-1 ±100; медиана adj_best_f1_random "
            "0,6770; VUS-ROC/PR (ZS 0,5758 / 0,6497, FT 0,5521 / 0,6500); справочный ZS с "
            "даунсэмплингом ×10 (AUC-PR 0,0225, adjF1 0,8733); discord (AUC-PR 0,0111 на 198); "
            "overlap stride 128 (ZS 0,0131, FT 0,0158); interleaved-4 в сетке (ZS 0,0139, FT 0,0110).\n\n"
            "Мы используем рабочую точку `window_mse` как инженерный компромисс на 198 и явно "
            "отделяем её от панельного первичного вывода по AUC-PR; все строки вспомогательных "
            "таблиц помечены role=auxiliary в артефактах прогона."
        )
    )

    # --- 8 ---
    # Заключение и ссылки на артефакты results/ для проверяющего.
    # Ячейка ноутбука №30 в списке cells.
    cells.append(
        md_cell(
            "## 8. Итоги, время прогона и ограничения\n\n"
            "Мы фиксируем воспроизводимость: hash конфигурации в начале и в конце ноутбука, "
            "фактическое время и список файлов в `run_manifest.json`."
        )
    )
    # Ячейка ноутбука №31 в списке cells.
    cells.append(
        code_cell(
            "# @title Время прогона и config_sha256\n"
            "# Оценка и факт времени, лимит бюджета и git_commit из manifest.\n"
            'with open(RESULTS_DIR / "run_budget_summary.json", encoding="utf-8") as fh:\n'
            "    budget = json.load(fh)\n"
            'est_s = budget.get("estimate_seconds", budget.get("total_seconds", 0.0))\n'
            "# Человекочитаемые минуты и лимит RUN_BUDGET_MIN из сметы.\n"
            "print(\n"
            "    f\"Оценка: {budget.get('estimate_minutes', est_s / 60):.2f} мин \"\n"
            '    f"({float(est_s):.2f} с)"\n'
            ")\n"
            "print(f\"Лимит RUN_BUDGET_MIN: {budget.get('run_budget_min')} мин\")\n"
            'if "actual_seconds" in budget:\n'
            "    print(\n"
            "        f\"Факт: {budget['actual_minutes']:.2f} мин \"\n"
            "        f\"({budget['actual_seconds']:.2f} с)\"\n"
            "    )\n"
            "print(json.dumps(budget, indent=2, ensure_ascii=False))\n"
            "# Git-коммит и хеш конфига из manifest полного прогона.\n"
            'with open(RESULTS_DIR / "run_manifest.json", encoding="utf-8") as fh:\n'
            "    manifest = json.load(fh)\n"
            'print("git_commit:", manifest.get("git_commit"))\n'
            'print("config_sha256:", manifest.get("config_sha256"))'
        )
    )
    # Финальный markdown без кода — выводы для рецензента.
    cells.append(
        md_cell(
            "### Итоговые выводы и ограничения\n\n"
            "На панели из восьми рядов мы получаем отрицательный результат по первичной гипотезе: "
            "после поправки Холма не видим стабильного преимущества FT ни над ZS, ни над BB по "
            "AUC-PR. При этом на ряде 198 рабочая точка `window_mse` после дообучения головы "
            "даёт практически полезный компромисс precision/recall и попадание в UCR-окно "
            "(hit=1), тогда как zero-shot с тем же score хуже по F1 и hit.\n\n"
            "Мы осознанно не применяем даунсэмплинг ×10 в основном протоколе (в статье MOMENT "
            "он описан для длинных рядов; у нас только справочная ветка на 198). Возможно "
            "пересечение предобучения MOMENT с наборами вроде TSB-UAD и UCR; мы не можем "
            "исключить утечку на уровне корпуса, только контролируем утечку в нашем split. "
            "Adjusted best F1 остаётся хрупкой оракульной метрикой; AUC-PR и устойчивые score "
            "(оконный MSE, сглаживание по периоду) мы считаем более честными для отчёта.\n\n"
            "Для собственной модели на промышленных рядах мы рекомендуем: фиксировать протокол "
            "split до прогона, отчитывать панель рядов с поправкой на множественные сравнения, "
            "подбирать score и порог только на validation (при необходимости с синтетической "
            "вставкой) и резервировать полный GPU-бюджет: фактическое время прогона и оценка "
            "напечатаны в ячейке выше; в нашем прогоне на T4 оно составило около 105,1 мин "
            "(6303,5 с) при оценке около 111,8 мин и лимите 150 мин."
        )
    )

    # Метаданные GPU обязательны для validate_notebook перед коммитом.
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
    """Записывает ноутбук на диск, вставляя setup после заголовка."""
    nb = build()
    first_code = (
        nb["cells"][1] if nb["cells"][0]["cell_type"] == "markdown" else None
    )
    # SETUP_CODE — единственная ячейка с import src; вставляется после титула.
    setup = code_cell(SETUP_CODE)
    nb["cells"].insert(1, setup)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Wrote", OUT, "cells:", len(nb["cells"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
