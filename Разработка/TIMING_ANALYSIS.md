# Разбор времени полного прогона (Run #4 / #5)

## Наблюдение Colab T4 (run #4)

| Этап | Факт | Ожидание (trial) |
|---|---:|---:|
| `moment_ft_main` 15 эпох | ~949 s (~63 s/эпоха) | ~382 s (25.5 s/эпоха) |
| `panel_182` (22 fit-окна) | ~592 s | ~18 s (только по fit-окнам) |

**14 снятых загрузок модели** ≈ 14×18 s ≈ **4–5 мин** — не объясняют ~65 мин overrun.

## CPU-профиль (small, `scripts/run_timing_profile.py`)

Операции **масштабируются** с числом окон / длиной теста: `moment_infer_batches`, `finetune_train_batch_loop`, `metric_adjbestf1` (~0.65 s на 78k точек CPU large).

**Не масштабируется на GPU (Colab):** wall-time **одной эпохи FT large** ~**63 s** при 22 и при 310 fit-окнах — доминирует постоянная составляющая (низкая утилизация GPU при малом числе батчей, фиксированные затраты фреймворка, val-recon каждую эпоху). Отсюда panel_182 ≈ 10×63 s + инференс.

## Исправления без смены методологии

1. `MomentModelCache` — без повторного `from_pretrained` на панели.
2. Сетка раздела 7 — `adjbestf1` **один раз на score_kind** (тест `test_grid_adj_best_f1_cached_parity`).
3. Инструментация `src/timing.py` → строки с `operation` в `results/full_run_timing.csv`.

## Смета

`scripts/run_budget_estimate.py`: GPU infer/train — trial + **калибровка 63 s/эпоха** (Colab #4); метрики — ~0.65 s / 78k точек × длина test × число методов.