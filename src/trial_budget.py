"""Экстраполяция полного прогона по результатам пробного замера."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    DEFAULT_CONFIG,
    PANEL_SERIES_IDS,
    RESULTS_DIR,
    STRIDE_EVAL,
    STRIDE_FIT,
    config_sha256,
)
from src.pipeline_main import prepare_series_context
from src.windows import WindowDataset

# Потолок сессии Colab для автоматических сокращений (минуты).
DEFAULT_SESSION_CEILING_MIN = 120

PANEL_6_SERIES_IDS = [198, 199, 152, 167, 195, 209]

# Оценка раздела 7 + статистики (секунды), если не замеряли отдельно.
DEFAULT_SECTION7_SECONDS = 240.0
DEFAULT_STATS_SECONDS = 45.0


def _round_budget_minutes(minutes: float) -> int:
    """Округляет бюджет вверх до кратности 5 минутам."""
    return int(math.ceil(minutes / 5.0) * 5)


def _window_counts(
    uid: int, main_series: bool = False
) -> tuple[int, int, int]:
    """Считает число окон val, test и fit для ряда.

    Параметры:
        uid: id ряда UCR.
        main_series: жёсткий split для 198.
    Возвращает:
        (n_val, n_test, n_fit).
    """
    # Те же splits и stride, что и в полном прогоне для uid.
    ctx = prepare_series_context(uid, main_series=main_series and uid == 198)
    values = ctx["values"]
    labels = ctx["labels"]
    splits = ctx["splits"]
    val_ds = WindowDataset(values, labels, splits["val"], STRIDE_EVAL)
    test_ds = WindowDataset(values, labels, splits["test"], STRIDE_EVAL)
    fit_ds = WindowDataset(values, labels, splits["fit"], STRIDE_FIT)
    return len(val_ds), len(test_ds), len(fit_ds)


def extrapolate_from_trial(
    timing_df: pd.DataFrame,
    panel_series_ids: list[int],
    max_epochs_main: int,
    max_epochs_panel: int,
    model_size: str,
    section7_s: float = DEFAULT_SECTION7_SECONDS,
    stats_s: float = DEFAULT_STATS_SECONDS,
) -> dict[str, Any]:
    """Экстраполирует время полного прогона по строкам trial_timing.

    Параметры:
        timing_df: таблица этапов пробного замера.
        panel_series_ids: список id рядов панели.
        max_epochs_main: предел эпох на основном ряде.
        max_epochs_panel: предел эпох на панели.
        model_size: large или small.
        section7_s: оценка времени раздела 7.
        stats_s: оценка времени статистики.
    Возвращает:
        Словарь с полями total_seconds, breakdown и параметрами.
    """
    rows = {str(r["stage"]): r for _, r in timing_df.iterrows()}

    t_load = float(rows["load_weights"]["seconds"])
    inf198 = rows["zero_shot_infer_198"]
    t_inf_198 = float(inf198["seconds"])
    n_val_198 = int(inf198["n_val_windows"])
    n_test_198 = int(inf198["n_test_windows"])
    n_win_inf_198 = n_val_198 + n_test_198

    ft_row = rows["finetune_1_epoch_198"]
    t_epoch = float(ft_row["seconds"])
    n_fit_198 = int(ft_row["n_fit_windows"])

    # Линейная оценка: секунды инференса / число окон val+test.
    per_window_infer = t_inf_198 / max(n_win_inf_198, 1)

    # Ряд 198 (MAX_EPOCHS_MAIN): ZS+FT инференс и обучение.
    main_infer = 2 * per_window_infer * n_win_inf_198
    main_ft = t_epoch * max_epochs_main * (n_fit_198 / max(n_fit_198, 1))
    # t_epoch измерен на n_fit_198 окон за 1 эпоху
    main_total = main_infer + main_ft

    panel_total = 0.0
    panel_detail: list[dict[str, Any]] = []
    # Каждый ряд панели: 2×инференс + FT с масштабом по n_fit.
    for uid in panel_series_ids:
        n_val, n_test, n_fit = _window_counts(uid, main_series=False)
        n_inf = n_val + n_test
        infer_s = 2 * per_window_infer * n_inf
        # Эпохи panel умножаются на отношение fit-окон к ряду 198.
        ft_s = t_epoch * max_epochs_panel * (n_fit / max(n_fit_198, 1))
        series_s = infer_s + ft_s
        panel_total += series_s
        panel_detail.append(
            {
                "series_id": uid,
                "n_fit_windows": n_fit,
                "n_infer_windows": n_inf,
                "seconds_est": series_s,
            }
        )

    # Вторая загрузка весов FT в пробе; в полном прогоне — больше.
    # Запас на повторные load весов и этап бейзлайнов.
    t_setup = t_load * 2.5
    baselines_s = 30.0
    total_s = (
        t_setup + baselines_s + main_total + panel_total + section7_s + stats_s
    )

    return {
        "total_seconds": total_s,
        "total_minutes": total_s / 60.0,
        "per_window_infer_s": per_window_infer,
        "t_epoch_s": t_epoch,
        "n_fit_198": n_fit_198,
        "main_seconds": main_total,
        "panel_seconds": panel_total,
        "panel_detail": panel_detail,
        "model_size": model_size,
        "max_epochs_main": max_epochs_main,
        "max_epochs_panel": max_epochs_panel,
        "panel_series_ids": list(panel_series_ids),
    }


def propose_run_config(
    timing_df: pd.DataFrame,
    base_config: dict[str, Any] | None = None,
    session_ceiling_min: float = DEFAULT_SESSION_CEILING_MIN,
) -> dict[str, Any]:
    """Строит предложение run_config с сокращениями по техдизайну.

    Параметры:
        timing_df: trial_timing.
        base_config: база; по умолчанию DEFAULT_CONFIG.
        session_ceiling_min: потолок RUN_BUDGET_MIN до сокращений.
    Возвращает:
        Полный словарь конфигурации для run_config_proposed.json.
    """
    # Экстраполяция из trial_timing и пошаговое ужатие панели/эпох под потолок.
    cfg = dict(base_config or DEFAULT_CONFIG)
    device = str(timing_df.iloc[0].get("device", "cuda"))
    # На CPU пробный замер → small для реалистичной экстраполяции.
    model_size = "small" if device == "cpu" else "large"

    max_epochs_main = int(cfg["max_epochs_main"])
    max_epochs_panel = int(cfg["max_epochs_panel"])
    panel_ids = list(PANEL_SERIES_IDS)
    reductions: list[str] = []

    def _build(
        panel: list[int], ep_main: int, ep_panel: int
    ) -> dict[str, Any]:
        """Конфиг с экстраполяцией времени для заданной панели."""
        # extrapolate_from_trial → RUN_BUDGET_MIN и STAGE_TIMEOUT_S.
        extra = extrapolate_from_trial(
            timing_df,
            panel,
            ep_main,
            ep_panel,
            model_size,
        )
        # Запас 30% к сырой экстраполяции, округление вверх до 5 мин.
        budget_min = _round_budget_minutes(extra["total_minutes"] * 1.3)
        stage_timeout_s = int(
            2
            * max(
                extra["main_seconds"],
                extra["panel_seconds"] / max(len(panel), 1),
            )
        )
        out = dict(cfg)
        # Дублируем ключи в верхнем регистре для ноутбука и run_config.
        out.update(
            {
                "trial_run": False,
                "model_size": model_size,
                "panel_series_ids": panel,
                "PANEL_SERIES": len(panel),
                "max_epochs_main": ep_main,
                "MAX_EPOCHS_MAIN": ep_main,
                "max_epochs_panel": ep_panel,
                "MAX_EPOCHS_PANEL": ep_panel,
                "MODEL_SIZE": model_size,
                "RUN_BUDGET_MIN": budget_min,
                "STAGE_TIMEOUT_S": stage_timeout_s,
                "extrapolation_seconds": extra["total_seconds"],
                "extrapolation_minutes_raw": extra["total_minutes"],
                "reductions_applied": list(reductions),
                "session_ceiling_min": session_ceiling_min,
            }
        )
        out["extrapolation_detail"] = extra
        return out

    # Базовый прогон без сокращений; цикл while может пересобрать конфиг.
    proposed = _build(panel_ids, max_epochs_main, max_epochs_panel)

    # Цепочка сокращений техдизайна, пока RUN_BUDGET_MIN выше потолка.
    while proposed["RUN_BUDGET_MIN"] > session_ceiling_min:
        if max_epochs_panel > 5:
            # Первый шаг: уменьшить эпохи FT на панели до 5.
            max_epochs_panel = 5
            reductions.append("MAX_EPOCHS_PANEL_10_to_5")
            proposed = _build(panel_ids, max_epochs_main, max_epochs_panel)
            continue
        if len(panel_ids) > 6:
            # Второй шаг: сократить панель до шести id из техдизайна.
            panel_ids = list(PANEL_6_SERIES_IDS)
            reductions.append("PANEL_8_to_6")
            proposed = _build(panel_ids, max_epochs_main, max_epochs_panel)
            continue
        reductions.append("budget_above_ceiling_no_further_reduction")
        proposed = _build(panel_ids, max_epochs_main, max_epochs_panel)
        break

    proposed["reductions_applied"] = reductions
    return proposed


def save_proposed_config(proposed: dict[str, Any]) -> Path:
    """Сохраняет предложение в results/run_config_proposed.json.

    Параметры:
        proposed: словарь конфигурации (extrapolation_detail сериализуется).
    Возвращает:
        Путь к файлу.
    """
    path = RESULTS_DIR / "run_config_proposed.json"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # detail вложен отдельно; sha256 — по «плоскому» конфигу без вложенности.
    export = {k: v for k, v in proposed.items() if k != "extrapolation_detail"}
    export["extrapolation_detail"] = proposed.get("extrapolation_detail", {})
    from src.config import config_for_hash

    export["config_sha256"] = config_sha256(config_for_hash(export))
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(export, fh, indent=2, ensure_ascii=False)
    return path


def format_proposed_for_display(proposed: dict[str, Any]) -> str:
    """Формирует краткий текст ключевых полей для печати в ноутбуке.

    Параметры:
        proposed: предложенная конфигурация.
    Возвращает:
        Многострочная строка.
    """
    # Фиксированный список ключей для печати в ноутбуке.
    keys = [
        "PANEL_SERIES",
        "panel_series_ids",
        "MAX_EPOCHS_MAIN",
        "MAX_EPOCHS_PANEL",
        "MODEL_SIZE",
        "STAGE_TIMEOUT_S",
        "RUN_BUDGET_MIN",
        "reductions_applied",
        "extrapolation_minutes_raw",
    ]
    lines = ["Предложенная конфигурация:"]
    for key in keys:
        if key in proposed:
            lines.append(f"  {key}: {proposed[key]}")
    return "\n".join(lines)
