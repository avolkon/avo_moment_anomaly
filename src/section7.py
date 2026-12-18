"""Раздел 7: score×порог, выбор на val с синтетической вставкой."""

from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import numpy as np

from src.config import STRIDE_EVAL
from src.extended_compare import (
    build_score_variants,
    grid_extended_rows,
    select_best_score_threshold_val,
)
from src.moment_interleaved import interleaved_scores_part
from src.moment_model import reconstruct_part
from src.synthetic import values_with_synthetic_val
from src.windows import WindowDataset


def score_variants_for_part(
    model,
    values: np.ndarray,
    labels: np.ndarray,
    part_slice: slice,
    device: str,
    batch_size: int,
    with_interleaved: bool,
) -> Dict[str, np.ndarray]:
    """Реконструкция части и виды score (interleaved при необходимости)."""
    # Одна реконструкция части; варианты score — из extended_compare.
    ds = WindowDataset(values, labels, part_slice, STRIDE_EVAL)
    recon = reconstruct_part(model, ds, batch_size=batch_size, device=device)
    x = values[part_slice]
    inter = None
    # Interleaved4 — опционально для сетки раздела 7.
    if with_interleaved:
        inter = interleaved_scores_part(
            model, ds, batch_size=batch_size, device=device
        )
    return build_score_variants(x, recon, interleaved_scores=inter)


def run_extended_section7(
    values: np.ndarray,
    labels: np.ndarray,
    splits: dict,
    series_anomaly: tuple[int, int],
    model_zs,
    model_ft,
    device: str,
    batch_size: int,
    seed: int,
    evaluate_fn: Callable,
) -> Tuple[List[dict], List[dict]]:
    """Сетка score×порог: val+синтетика, порог и отчёт на val/test."""
    # Для ZS и FT: варианты score, выбор пары на val_syn, полная сетка на test.
    val_sl, test_sl = splits["val"], splits["test"]
    # Синтетическая вставка на val для выбора score×порог без утечки test.
    values_syn, val_y_syn = values_with_synthetic_val(
        values, val_sl, seed=seed
    )
    test_y = labels[test_sl]

    # ext_rows — полная сетка; selected_rows — одна строка на метод.
    ext_rows: List[dict] = []
    selected_rows: List[dict] = []

    for method_tag, model in (
        ("MOMENT_large_zero_shot", model_zs),
        ("MOMENT_large_head_ft", model_ft),
    ):
        # Val на values_syn (с вставкой); val_clean и test — на исходном ряду.
        val_syn_map = score_variants_for_part(
            model,
            values_syn,
            labels,
            val_sl,
            device,
            batch_size,
            with_interleaved=True,
        )
        val_clean_map = score_variants_for_part(
            model,
            values,
            labels,
            val_sl,
            device,
            batch_size,
            with_interleaved=True,
        )
        test_map = score_variants_for_part(
            model,
            values,
            labels,
            test_sl,
            device,
            batch_size,
            with_interleaved=True,
        )

        # Выбор пары (score_kind, threshold_rule) только по val_syn.
        best_kind, best_rule = select_best_score_threshold_val(
            val_y_syn, val_syn_map
        )

        # Полная сетка на test; выбранная пара помечается primary_*.
        rows = grid_extended_rows(
            method_tag,
            val_clean_map,
            test_map,
            test_y,
            evaluate_fn,
        )
        for row in rows:
            # Роль строки: выбрано на val или только отчёт на test.
            row["selection_role"] = (
                "primary_val_selected"
                if row["score_kind"] == best_kind
                and row["threshold_rule"] == best_rule
                else "auxiliary_test_report"
            )
        ext_rows.extend(rows)
        chosen = [
            r for r in rows if r["selection_role"] == "primary_val_selected"
        ][0]
        # Дублируем kind/rule в выбранной строке для отчёта.
        chosen["val_selection_f1_kind"] = best_kind
        chosen["val_selection_f1_rule"] = best_rule
        selected_rows.append(chosen)

    return ext_rows, selected_rows
