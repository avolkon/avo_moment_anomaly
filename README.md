# avo_moment_anomaly

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/avolkon/avo_moment_anomaly/blob/cursor/stage-a-src-and-scripts-de65/notebooks/avo_moment_anomaly_UCR.ipynb)

Сессионный проект Практикума: **детекция аномалий** в UCR Anomaly Archive с foundation-моделью [MOMENT](https://moment-timeseries-foundation-model.github.io/) (режим `reconstruction`): zero-shot, linear probing головы, бейзлайны и статистическое сравнение.

## Структура

```
src/              библиотека пайплайна (данные, окна, метрики, MOMENT, статистика)
scripts/          запуск с CLI: бейзлайны, юнит-тесты, smoke MOMENT, пробный замер
notebooks/        avo_moment_anomaly_UCR.ipynb — итоговая сдача; run_colab.ipynb — запуск полного прогона
data/             8 рядов UCR + манифест sha256
results/          лёгкие csv/json/png артефактов прогонов
Разработка/       ТЗ, техдизайн, плейбук, харнесс
```

## Установка

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

При конфликте `transformers` в Colab: `pip install "transformers>=4.54.1,<5"` и перезапуск ядра.

## Локальный запуск (CPU)

```bash
python scripts/run_unit_tests.py
python scripts/run_baselines_main.py
python scripts/run_smoke_moment.py   # при наличии сети и RAM (small на CPU)
```

## Colab GPU

Откройте `notebooks/run_colab.ipynb` (метаданные: accelerator GPU). Первая ячейка клонирует репозиторий и ставит зависимости; далее — `run_trial_timing.py` и полный прогон по конфигурации.

## Протокол (кратко)

- Основной ряд **198 tiltAPB2**; split fit/val/test `0–40k / 40–50k / 50k–конец`.
- Окна 512; порог `max(score_val)`; метрики: adjusted best F1 (оракул), AUC-PR, AUC-ROC.
- Статистика на панели 8 рядов: Вилкоксон + Холм (m=2: FT vs ZS, FT vs BB) по AUC-PR.

Подробности — `Разработка/Техдизайн_avo_moment_anomaly.md`.

## Лицензии

MOMENT — MIT. Данные — UCR Time Series Anomaly Archive (Wu & Keogh, 2021).