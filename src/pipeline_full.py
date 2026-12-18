"""Полный прогон: бейзлайны, MOMENT, панель, статистика, раздел 7."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.baselines import (
    bb_selection_val_rows,
    evaluate_baseline_on_test,
    record_bb_selection_val,
)
from src.config import (
    PROJECT_ROOT,
    RESULTS_DIR,
    STRIDE_EVAL,
    STRIDE_FIT,
    verify_config_sha256,
)
from src.run_artifacts import (
    clear_results_dir,
    ensure_run_budget_summary_estimate,
    read_budget_estimate_seconds,
    update_run_budget_summary_actual,
    write_run_manifest,
)
from src.section7 import run_extended_section7
from src.metrics import evaluate_scores
from src.moment_model import (
    FTConfig,
    MomentModelCache,
    finetune_head,
    moment_scores_for_splits,
    reconstruct_part,
)
from src.pipeline_main import prepare_series_context
from src.protocol_checkpoint import run_protocol_checkpoints
from src.repro import control_randomness
from src.scores import threshold_from_val
from src.statistics import (
    panel_leave_one_out,
    panel_paired_tests,
    panel_per_series_deltas,
    series_198_auxiliary_rows,
)
from src.timing import flush_append, reset, set_context, timed
from src.windows import WindowDataset

# Оркестрация полного эксперимента UCR+MOMENT в каталог results/.


def load_run_config(path: Path | None = None) -> dict[str, Any]:
    """Загружает run_config.json."""
    path = path or RESULTS_DIR / "run_config.json"
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


class LimitedWindowDataset(WindowDataset):
    """Ограничение числа окон для dry-run."""

    def __init__(self, *args, max_windows: int | None = None, **kwargs):
        """Наследует WindowDataset; опционально обрезает список starts."""
        super().__init__(*args, **kwargs)
        if max_windows is not None and len(self.starts) > max_windows:
            self.starts = self.starts[:max_windows]

    def __len__(self) -> int:
        """Число окон после возможного урезания для dry-run."""
        return len(self.starts)


def _ds(
    values, labels, sl, stride, dry_run: bool, limit_train: bool = False
) -> LimitedWindowDataset:
    """Dry-run: укорачивает только fit; val/test без урезания."""
    if dry_run and limit_train:
        start = sl.start or 0
        end = min(sl.stop, start + 1024)
        sl = slice(start, end)
    # Dry-run: два окна на fit, полные val/test для проверки форм протокола.
    mw = 2 if dry_run and limit_train else None
    return LimitedWindowDataset(values, labels, sl, stride, max_windows=mw)


def _moment_metrics(
    model,
    values: np.ndarray,
    labels: np.ndarray,
    splits: dict,
    anomaly: tuple[int, int],
    batch_size: int,
    device: str,
    dry_run: bool,
    method_name: str,
) -> dict[str, Any]:
    """Метрики MOMENT на val/test: score, tau=max(val), evaluate_scores."""
    # Инференс или заглушка score при dry_run
    if dry_run:
        rng = np.random.default_rng(abs(method_name.__hash__()) % 2**31)
        val_scores = rng.random(splits["val"].stop - splits["val"].start)
        test_scores = rng.random(splits["test"].stop - splits["test"].start)
        runtime = 0.01
    else:
        # Реальный прогон: val/test score и wall-time инференса.
        val_scores, test_scores, runtime = moment_scores_for_splits(
            model,
            values,
            labels,
            splits,
            STRIDE_FIT,
            STRIDE_EVAL,
            batch_size=batch_size,
            device=device,
        )
    # Порог max на val и полный набор метрик на test.
    tau = threshold_from_val(val_scores, "max")
    m = evaluate_scores(
        labels[splits["test"]],
        test_scores,
        tau,
        anomaly_global=anomaly,
        test_start=splits["test"].start,
    )
    m["method"] = method_name
    m["runtime_s"] = runtime
    return m


def run_full_pipeline(
    config: dict[str, Any],
    dry_run: bool = False,
) -> dict[str, pd.DataFrame]:
    """Полный прогон с сохранением артефактов в results/."""
    # --- Старт прогона: каталоги, очистка results, юнит-тесты ---
    run_start_perf = time.perf_counter()
    run_start_utc = datetime.now(timezone.utc).isoformat()

    out_dir = RESULTS_DIR / "dry_run" if dry_run else RESULTS_DIR
    artifact_dir = out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if not dry_run:
        clear_results_dir(RESULTS_DIR)
        ensure_run_budget_summary_estimate(RESULTS_DIR)
        script = PROJECT_ROOT / "scripts" / "run_unit_tests.py"
        subprocess.run(
            [sys.executable, str(script)],
            cwd=PROJECT_ROOT,
            check=True,
            env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
        )
    else:
        ensure_run_budget_summary_estimate(artifact_dir)

    # --- Воспроизводимость, SHA конфига, тайминг ---
    control_randomness(config["seed"])
    sha = verify_config_sha256(config)
    print("config_sha256 (start):", sha)
    reset(clear=True)
    set_context("protocol_checkpoint", 198)

    # --- Устройство, размер модели и бюджет эпох ---
    model_size = config.get("MODEL_SIZE", config.get("model_size", "large"))
    if dry_run or not torch.cuda.is_available():
        model_size = "small"
    device = "cuda" if torch.cuda.is_available() and not dry_run else "cpu"
    max_epochs_main = 1 if dry_run else int(config.get("MAX_EPOCHS_MAIN", 15))
    max_epochs_panel = (
        1 if dry_run else int(config.get("MAX_EPOCHS_PANEL", 10))
    )
    panel_ids = list(config.get("panel_series_ids", []))
    if dry_run:
        panel_ids = panel_ids[:2]
    batch_inf = int(config.get("inference_batch_size", 32))
    batch_ft = int(config.get("finetune_batch_size", 16))
    # В dry_run панель и эпохи урезаны для smoke-теста артефактов.

    # --- Протокольные чекпоинты (контроль A/B до основного прогона) ---
    with timed("protocol_checkpoint_ab"):
        df_proto = run_protocol_checkpoints(
            model_size="small" if dry_run else model_size,
            device=device,
            batch_size=batch_inf,
            seed=int(config["seed"]),
            dry_run=dry_run,
        )
    print("protocol_checkpoint:\n", df_proto.to_string(index=False))

    # Основной прогон после контрольной точки протокола.
    set_context("full_run", "")
    timing_rows: list[dict[str, Any]] = []
    metrics_main_rows: list[dict[str, Any]] = []

    # --- Основной ряд 198: контекст данных ---
    ctx = prepare_series_context(198, main_series=True)
    series, values, labels, splits = (
        ctx["series"],
        ctx["values"],
        ctx["labels"],
        ctx["splits"],
    )

    # --- Выбор best baseline и оценка B0/B1/B2 на test ---
    # Baseline выбирается по val; test только для отчёта метрик.
    t0 = time.perf_counter()
    set_context("baselines_main", 198)
    with timed("select_best_baseline"):
        bb_auto, _ = bb_selection_val_rows(
            values, splits["val"], splits["fit"], seed=int(config["seed"])
        )
        bb = config.get("best_baseline") or bb_auto
        record_bb_selection_val(
            values,
            splits["val"],
            splits["fit"],
            active_bb=bb,
            seed=int(config["seed"]),
            results_dir=artifact_dir,
        )
    # Оценка всех бейзлайнов на test с пометкой выбранного BB.
    for method in ["B0_zscore", "B1_moving_average", "B2_isolation_forest"]:
        with timed("baseline_evaluate_test", method=method):
            m = evaluate_baseline_on_test(
                method, values, labels, splits, series.anomaly, "max"
            )
        m["runtime_s"] = 0.0
        m["is_bb"] = int(method == bb)
        metrics_main_rows.append(m)
    timing_rows.append(
        {"stage": "baselines_main", "seconds": time.perf_counter() - t0}
    )

    # --- Кэш MOMENT: две копии весов ZS/FT ---
    # Одна загрузка large: FT стартует от копии ZS без повторного download.
    t0 = time.perf_counter()
    set_context("moment_model_cache_init", 198)
    with timed("moment_model_cache_init"):
        cache = MomentModelCache(model_size, device)
    timing_rows.append(
        {
            "stage": "moment_model_cache_init",
            "seconds": time.perf_counter() - t0,
        }
    )

    # --- Zero-shot MOMENT на ряде 198 ---
    # Порог tau=max(val SE); test не участвует в выборе порога.
    t0 = time.perf_counter()
    set_context("moment_zs_main", 198)
    with timed("moment_reset_zero_shot"):
        model_zs = cache.reset_zero_shot()
    m_zs = _moment_metrics(
        model_zs,
        values,
        labels,
        splits,
        series.anomaly,
        batch_inf,
        device,
        dry_run,
        "MOMENT_large_zero_shot",
    )
    metrics_main_rows.append(m_zs)
    timing_rows.append(
        {"stage": "moment_zs_main", "seconds": time.perf_counter() - t0}
    )

    # --- Fine-tune головы и оценка FT на ряде 198 ---
    # Fit только на train-префиксе fit; val для early-stop/порога.
    t0 = time.perf_counter()
    set_context("moment_ft_main", 198)
    with timed("moment_reset_for_finetune"):
        model_ft = cache.reset_for_finetune()
    # Linear probing головы на fit-окнах с валидацией по val-mse.
    ft_res = finetune_head(
        model_ft,
        _ds(
            values,
            labels,
            splits["fit"],
            STRIDE_FIT,
            dry_run,
            limit_train=True,
        ),
        _ds(values, labels, splits["val"], STRIDE_EVAL, dry_run),
        values,
        splits["val"],
        FTConfig(max_epochs=max_epochs_main, batch_size=batch_ft, patience=3),
        device=device,
    )
    pd.DataFrame(ft_res.history).to_csv(
        artifact_dir / "ft_history.csv", index=False
    )
    m_ft = _moment_metrics(
        model_ft,
        values,
        labels,
        splits,
        series.anomaly,
        batch_inf,
        device,
        dry_run,
        "MOMENT_large_head_ft",
    )
    metrics_main_rows.append(m_ft)
    timing_rows.append(
        {"stage": "moment_ft_main", "seconds": time.perf_counter() - t0}
    )

    df_main = pd.DataFrame(metrics_main_rows)
    # Таблица метрик ряда 198: бейзлайны + MOMENT ZS/FT.
    df_main.to_csv(artifact_dir / "metrics_main.csv", index=False)

    # --- Панель: BB + ZS + FT для каждого series_id ---
    # Восемь рядов манифеста: те же методы, но panel split (val=20% train).
    panel_rows: list[dict[str, Any]] = []
    # Для каждого ряда панели: BB, ZS и FT с теми же эпохами.
    for uid in panel_ids:
        t_series = time.perf_counter()
        set_context(f"panel_{uid}", uid)
        with timed("prepare_series_context"):
            p = prepare_series_context(uid, main_series=False)
        pv, plab, pspl, pan = (
            p["values"],
            p["labels"],
            p["splits"],
            p["series"].anomaly,
        )

        # Лучший бейзлайн BB на test панельного ряда.
        m_bb = evaluate_baseline_on_test(bb, pv, plab, pspl, pan, "max")
        m_bb.update(series_id=uid, method=bb, is_bb=1)
        panel_rows.append(m_bb)

        pzs = cache.reset_zero_shot()
        mpzs = _moment_metrics(
            pzs,
            pv,
            plab,
            pspl,
            pan,
            batch_inf,
            device,
            dry_run,
            "MOMENT_large_zero_shot",
        )
        mpzs["series_id"] = uid
        panel_rows.append(mpzs)

        # FT головы на панели с отдельным чекпоинтом по series_id.
        pft = cache.reset_for_finetune()
        finetune_head(
            pft,
            _ds(pv, plab, pspl["fit"], STRIDE_FIT, dry_run, limit_train=True),
            _ds(pv, plab, pspl["val"], STRIDE_EVAL, dry_run),
            pv,
            pspl["val"],
            FTConfig(max_epochs=max_epochs_panel, batch_size=batch_ft),
            checkpoint_name=f"moment_head_panel_{uid}.pt",
            device=device,
        )
        mpft = _moment_metrics(
            pft,
            pv,
            plab,
            pspl,
            pan,
            batch_inf,
            device,
            dry_run,
            "MOMENT_large_head_ft",
        )
        mpft["series_id"] = uid
        panel_rows.append(mpft)
        timing_rows.append(
            {
                "stage": f"panel_{uid}",
                "seconds": time.perf_counter() - t_series,
            }
        )

    df_panel = pd.DataFrame(panel_rows)
    # По три строки на ряд: BB, zero-shot и fine-tune.
    df_panel.to_csv(artifact_dir / "metrics_panel.csv", index=False)

    # --- Статистика панели: Wilcoxon, Холм, LOO, дельты ---
    # Попарные сравнения AUC-PR с поправкой Holm для таблиц significance.
    # Первичные парные тесты по AUC-PR и вспомогательные метрики.
    sig_rows = panel_paired_tests(df_panel, metric="auc_pr", bb_method=bb)
    for aux_metric in ("auc_roc", "adj_best_f1"):
        sig_rows.extend(
            panel_paired_tests(
                df_panel,
                metric=aux_metric,
                bb_method=bb,
                role="auxiliary",
                apply_holm=False,
            )
        )

    per_series = panel_per_series_deltas(df_panel, bb, metric="auc_pr")
    per_series.to_csv(artifact_dir / "per_series_deltas.csv", index=False)
    loo_df = panel_leave_one_out(df_panel, bb, metric="auc_pr")
    # Медиана дельт по сравнениям для сводной строки LOO.
    median_rows = []
    for comp in per_series["comparison"].unique():
        sub = per_series[per_series["comparison"] == comp]
        median_rows.append(
            {
                "left_out_series_id": -1,
                "comparison": comp,
                "metric": "auc_pr",
                "delta": float(sub["delta"].median()),
                "ci_low": np.nan,
                "ci_high": np.nan,
                "p_value": np.nan,
                "test": "median_per_series",
                "n": len(sub),
                "role": "auxiliary",
                "level": "panel_8_loo",
            }
        )
    loo_out = pd.concat([loo_df, pd.DataFrame(median_rows)], ignore_index=True)
    loo_out.to_csv(artifact_dir / "sensitivity_loo.csv", index=False)
    # sensitivity_loo: LOO + медианы per_series для отчёта.

    # --- Ряд 198: сохранение test score и auxiliary significance ---
    # Score CSV на test для графиков ноутбука и BB-significance.
    test_sl = splits["test"]
    if not dry_run:
        from src.baselines import compute_baseline_scores
        from src.scores import score_from_recon

        # Сохранение npz со score ZS/FT/BB и вспомогательная significance.
        tds = WindowDataset(values, labels, test_sl, STRIDE_EVAL)
        test_recon_zs = reconstruct_part(
            model_zs, tds, batch_inf, device=device
        )
        test_recon_ft = reconstruct_part(
            model_ft, tds, batch_inf, device=device
        )
        bb_scores = compute_baseline_scores(bb, values, splits["fit"])[test_sl]
        zs_scores = score_from_recon(values[test_sl], test_recon_zs, "se")
        ft_scores = score_from_recon(values[test_sl], test_recon_ft, "se")
        val_sl = splits["val"]
        val_ds = WindowDataset(values, labels, val_sl, STRIDE_EVAL)
        val_recon_zs = reconstruct_part(
            model_zs, val_ds, batch_inf, device=device
        )
        val_recon_ft = reconstruct_part(
            model_ft, val_ds, batch_inf, device=device
        )
        zs_val_scores = score_from_recon(values[val_sl], val_recon_zs, "se")
        ft_val_scores = score_from_recon(values[val_sl], val_recon_ft, "se")
        tau_zs = threshold_from_val(zs_val_scores, "max")
        tau_ft = threshold_from_val(ft_val_scores, "max")
        # Архив скоров и порогов для ноутбука и section7.
        np.savez_compressed(
            artifact_dir / "moment_test_scores_198.npz",
            zs_se=zs_scores.astype(np.float32),
            ft_se=ft_scores.astype(np.float32),
            tau_zs=np.float64(tau_zs),
            tau_ft=np.float64(tau_ft),
            test_start=np.int64(test_sl.start or 0),
        )
        sig_rows.extend(
            series_198_auxiliary_rows(
                values,
                labels,
                splits,
                zs_scores,
                ft_scores,
                bb_scores,
                test_recon_zs,
                test_recon_ft,
                tds,
            )
        )
    elif dry_run:
        # Заглушка npz для dry-run без загрузки MOMENT.
        n_test = test_sl.stop - (test_sl.start or 0)
        rng = np.random.default_rng(42)
        np.savez_compressed(
            artifact_dir / "moment_test_scores_198.npz",
            zs_se=rng.random(n_test).astype(np.float32),
            ft_se=rng.random(n_test).astype(np.float32),
            tau_zs=np.float64(0.5),
            tau_ft=np.float64(0.5),
            test_start=np.int64(test_sl.start or 0),
        )

    df_sig = pd.DataFrame(sig_rows)
    # --- Раздел 7: extended score/threshold и eval_fn для auxiliary ---
    # Панель + ряд 198 auxiliary в одном significance.csv.
    df_sig.to_csv(artifact_dir / "significance.csv", index=False)

    def eval_fn(y, s, tau, adj_best_f1_value=None):
        """Обёртка evaluate_scores с границами аномалии ряда 198."""
        # event-метрики требуют глобальных границ аномалии и смещения test.
        return evaluate_scores(
            y,
            s,
            tau,
            anomaly_global=series.anomaly,
            test_start=splits["test"].start,
            adj_best_f1_value=adj_best_f1_value,
        )

    t0 = time.perf_counter()
    set_context("extended_section7", 198)
    ext_rows: list[dict] = []
    selected_rows: list[dict] = []
    if dry_run:
        # Минимальная строка сетки score×порог без полного section7.
        ext_rows = [
            {
                "method": "dry_run",
                "score_kind": "se",
                "threshold_rule": "max",
                "selection_role": "primary_val_selected",
            }
        ]
    else:
        ext_rows, selected_rows = run_extended_section7(
            values,
            labels,
            splits,
            series.anomaly,
            cache.reset_zero_shot(),
            model_ft,
            device,
            batch_inf,
            int(config["seed"]),
            eval_fn,
        )
    df_ext = pd.DataFrame(ext_rows)
    df_ext.to_csv(artifact_dir / "extended_score_threshold.csv", index=False)
    if selected_rows:
        pd.DataFrame(selected_rows).to_csv(
            artifact_dir / "extended_selected.csv", index=False
        )
    timing_rows.append(
        {"stage": "extended_section7", "seconds": time.perf_counter() - t0}
    )

    # --- Section 7 auxiliary (вне Холма) ---
    # Варианты score/stride вне primary сетки; ошибки групп не валят прогон.
    t0 = time.perf_counter()
    from src.section7_auxiliary import run_section7_auxiliary

    # Девять вспомогательных групп score (role=auxiliary).
    aux_res = run_section7_auxiliary(
        values,
        labels,
        splits,
        series.anomaly,
        model_zs if not dry_run else None,
        model_ft if not dry_run else None,
        device,
        batch_inf,
        config,
        panel_ids,
        eval_fn,
        results_dir=artifact_dir,
        dry_run=dry_run,
    )
    wp_df = aux_res["working"]
    # Неуспешные группы auxiliary не роняют весь прогон.
    if aux_res.get("failed_groups"):
        print(
            "section7_auxiliary FAILED (см. aux_errors.json):",
            ", ".join(aux_res["failed_groups"]),
        )
    if not dry_run and selected_rows:
        from src.section7_auxiliary import enrich_working_point_section7

        enrich_working_point_section7(artifact_dir, selected_rows)
    timing_rows.append(
        {"stage": "section7_auxiliary", "seconds": time.perf_counter() - t0}
    )

    # --- Сводка тайминга, бюджета и run_manifest ---
    # manifest: версии, sha конфига, длительность этапов для воспроизводимости.
    actual_total = time.perf_counter() - run_start_perf
    run_end_utc = datetime.now(timezone.utc).isoformat()

    ops_path = artifact_dir / "full_run_timing_ops.csv"
    flush_append(ops_path)
    # Стадии прогона и покомпонентные операции в одном CSV.
    df_stages = pd.DataFrame(timing_rows)
    df_stages["operation"] = "stage_total"
    df_stages["actual_seconds"] = df_stages["seconds"]
    df_stages["record_type"] = "actual"
    df_ops = pd.read_csv(ops_path) if ops_path.exists() else pd.DataFrame()
    if not df_ops.empty:
        df_ops["actual_seconds"] = df_ops.get(
            "seconds", df_ops.get("actual_seconds")
        )
        df_ops["record_type"] = "actual"
    df_timing = pd.concat([df_stages, df_ops], ignore_index=True, sort=False)
    df_timing["run_start_utc"] = run_start_utc
    df_timing["run_end_utc"] = run_end_utc
    df_timing.to_csv(artifact_dir / "full_run_timing.csv", index=False)
    # full_run_timing: стадии + покомпонентные операции timed().

    # Фактическое время и сравнение со сметой RUN_BUDGET_MIN.
    estimate_seconds = read_budget_estimate_seconds(RESULTS_DIR)
    update_run_budget_summary_actual(
        actual_total,
        run_start_utc,
        run_end_utc,
        estimate_seconds=estimate_seconds,
        results_dir=artifact_dir,
    )

    sha_end = verify_config_sha256(config)
    print("config_sha256 (end):", sha_end)
    if not dry_run:
        write_run_manifest(
            sha_end,
            run_start_utc,
            run_end_utc,
            aux_failed_groups=aux_res.get("failed_groups"),
            results_dir=RESULTS_DIR,
        )

    # Словарь датафреймов для скрипта run_full_pipeline.py.
    return {
        "metrics_main": df_main,
        "metrics_panel": df_panel,
        "significance": df_sig,
        "extended": df_ext,
        "working_point": wp_df,
        "timing": df_timing,
    }
