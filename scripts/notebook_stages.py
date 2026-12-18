"""Поэтапный прогон для автономного ноутбука (in-memory, без results/)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.baselines import (
    bb_selection_val_rows,
    compute_baseline_scores,
    evaluate_baseline_on_test,
)
from src.metrics import evaluate_scores
from src.moment_model import (
    FTConfig,
    MomentModelCache,
    finetune_head,
    load_moment_model,
    moment_scores_for_splits,
    reconstruct_part,
)
from src.pipeline_main import prepare_series_context
from src.repro import control_randomness
from src.scores import score_from_recon, threshold_from_val
from src.section7 import run_extended_section7
from src.section7_auxiliary import (
    enrich_working_point_section7,
    run_section7_auxiliary,
)
from src.statistics import (
    panel_leave_one_out,
    panel_paired_tests,
    panel_per_series_deltas,
    series_198_auxiliary_rows,
)
from src.timing import reset, set_context, timed
from src.windows import WindowDataset

# Импортируется в ноутбук после склейки модулей; здесь — для тестов из репо.


@dataclass
class NotebookRun:
    """Состояние полного прогона между ячейками разделов."""

    config: dict[str, Any]
    dry_run: bool = False
    device: str = "cpu"
    model_size: str = "large"
    max_epochs_main: int = 15
    max_epochs_panel: int = 10
    panel_ids: list[int] = field(default_factory=list)
    batch_inf: int = 32
    batch_ft: int = 16
    timing_rows: list[dict[str, Any]] = field(default_factory=list)
    metrics_main_rows: list[dict[str, Any]] = field(default_factory=list)
    panel_rows: list[dict[str, Any]] = field(default_factory=list)
    cache: Any = None
    ctx: Optional[dict] = None
    bb: Optional[str] = None
    model_zs: Any = None
    model_ft: Any = None
    run_start_perf: float = 0.0
    run_start_utc: str = ""
    sig_rows: list[dict] = field(default_factory=list)


NB_RUN: Optional[NotebookRun] = None


def _put_frame(name: str, df: pd.DataFrame) -> None:
    """Сохраняет копию DataFrame в NOTEBOOK_ARTIFACTS."""
    NOTEBOOK_ARTIFACTS[name] = df.copy()


def _put_dict(name: str, data: dict) -> None:
    """Сохраняет словарь в NOTEBOOK_ARTIFACTS."""
    NOTEBOOK_ARTIFACTS[name] = data


class LimitedWindowDataset(WindowDataset):
    """Ограничение числа окон для dry-run."""

    def __init__(self, *args, max_windows: int | None = None, **kwargs):
        """Опционально обрезает список окон до max_windows."""
        super().__init__(*args, **kwargs)
        if max_windows is not None and len(self.starts) > max_windows:
            self.starts = self.starts[:max_windows]

    def __len__(self) -> int:
        """Число окон после возможного обрезания."""
        return len(self.starts)


def _ds(values, labels, sl, stride, dry_run: bool, limit_train: bool = False):
    """WindowDataset с укорочением окон в dry-run."""
    # Dry-run: меньше окон на fit для быстрой проверки ячеек.
    if dry_run and limit_train:
        start = sl.start or 0
        end = min(sl.stop, start + 1024)
        sl = slice(start, end)
    mw = 2 if dry_run and limit_train else None
    return LimitedWindowDataset(values, labels, sl, stride, max_windows=mw)


def _moment_metrics(
    model,
    values,
    labels,
    splits,
    anomaly,
    batch_size,
    device,
    dry_run,
    method_name,
):
    """Метрики MOMENT на test с порогом max по val."""
    # В dry-run подставляем случайные score фиксированной длины.
    if dry_run:
        rng = np.random.default_rng(abs(method_name.__hash__()) % 2**31)
        val_scores = rng.random(splits["val"].stop - splits["val"].start)
        test_scores = rng.random(splits["test"].stop - splits["test"].start)
        runtime = 0.01
    else:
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


def nb_run_configure(config: dict, dry_run: bool) -> NotebookRun:
    """Инициализирует прогон: устройство, эпохи, панель (как pipeline_full)."""
    global NB_RUN
    # Сброс артефактов и таймера перед разделом 3.
    NOTEBOOK_ARTIFACTS.clear()
    control_randomness(int(config["seed"]))
    reset(clear=True)
    model_size = config.get(
        "MODEL_SIZE", config.get("model_size", "large")
    )
    if dry_run or not __import__("torch").cuda.is_available():
        model_size = "small"
    device = (
        "cuda"
        if __import__("torch").cuda.is_available() and not dry_run
        else "cpu"
    )
    panel_ids = list(config.get("panel_series_ids", PANEL_SERIES_IDS))
    if dry_run:
        panel_ids = panel_ids[:2]
    NB_RUN = NotebookRun(
        config=config,
        dry_run=dry_run,
        device=device,
        model_size=model_size,
        max_epochs_main=(
            1 if dry_run else int(config.get("MAX_EPOCHS_MAIN", 15))
        ),
        max_epochs_panel=(
            1 if dry_run else int(config.get("MAX_EPOCHS_PANEL", 10))
        ),
        panel_ids=panel_ids,
        batch_inf=int(config.get("inference_batch_size", 32)),
        batch_ft=int(config.get("finetune_batch_size", 16)),
        run_start_perf=time.perf_counter(),
        run_start_utc=datetime.now(timezone.utc).isoformat(),
    )
    ctx = prepare_series_context(198, main_series=True)
    NB_RUN.ctx = ctx
    set_context("full_run", "")
    return NB_RUN


def nb_stage3_baselines() -> None:
    """§3: выбор BB и метрики B0–B2 на test 198."""
    # Тот же порядок, что pipeline_full: BB на val, метрики на test.
    r = NB_RUN
    assert r and r.ctx
    values = r.ctx["values"]
    labels = r.ctx["labels"]
    splits = r.ctx["splits"]
    series = r.ctx["series"]
    t0 = time.perf_counter()
    set_context("baselines_main", 198)
    with timed("select_best_baseline"):
        bb_auto, _ = bb_selection_val_rows(
            values, splits["val"], splits["fit"], seed=int(r.config["seed"])
        )
        r.bb = r.config.get("best_baseline") or bb_auto
        _, bb_rows = bb_selection_val_rows(
            values, splits["val"], splits["fit"], seed=int(r.config["seed"])
        )
        _put_frame("bb_selection_val", pd.DataFrame(bb_rows))
    r.metrics_main_rows = []
    for method in ["B0_zscore", "B1_moving_average", "B2_isolation_forest"]:
        with timed("baseline_evaluate_test", method=method):
            m = evaluate_baseline_on_test(
                method, values, labels, splits, series.anomaly, "max"
            )
        m["runtime_s"] = 0.0
        m["is_bb"] = int(method == r.bb)
        r.metrics_main_rows.append(m)
    _put_frame("metrics_main", pd.DataFrame(r.metrics_main_rows))
    r.timing_rows.append(
        {"stage": "baselines_main", "seconds": time.perf_counter() - t0}
    )


def nb_stage4_moment_zs() -> None:
    """§4: кэш MOMENT и zero-shot метрики на 198."""
    # Кэш модели один на ZS/FT; здесь только reset_zero_shot.
    r = NB_RUN
    assert r and r.ctx
    values = r.ctx["values"]
    labels = r.ctx["labels"]
    splits = r.ctx["splits"]
    series = r.ctx["series"]
    if r.cache is None:
        t0 = time.perf_counter()
        set_context("moment_model_cache_init", 198)
        with timed("moment_model_cache_init"):
            r.cache = MomentModelCache(r.model_size, r.device)
        r.timing_rows.append(
            {
                "stage": "moment_model_cache_init",
                "seconds": time.perf_counter() - t0,
            }
        )
    t0 = time.perf_counter()
    set_context("moment_zs_main", 198)
    with timed("moment_reset_zero_shot"):
        r.model_zs = r.cache.reset_zero_shot()
    m_zs = _moment_metrics(
        r.model_zs,
        values,
        labels,
        splits,
        series.anomaly,
        r.batch_inf,
        r.device,
        r.dry_run,
        "MOMENT_large_zero_shot",
    )
    rows = list(r.metrics_main_rows) if r.metrics_main_rows else []
    rows = [
        x
        for x in rows
        if not str(x.get("method", "")).startswith("MOMENT")
    ]
    rows.append(m_zs)
    r.metrics_main_rows = rows
    _put_frame("metrics_main", pd.DataFrame(r.metrics_main_rows))
    r.timing_rows.append(
        {"stage": "moment_zs_main", "seconds": time.perf_counter() - t0}
    )


def nb_stage5_moment_ft() -> None:
    """§5: linear probing и метрики FT на 198."""
    # Linear probing головы: эпохи из конфига, patience как в pipeline.
    r = NB_RUN
    assert r and r.ctx and r.cache
    values = r.ctx["values"]
    labels = r.ctx["labels"]
    splits = r.ctx["splits"]
    series = r.ctx["series"]
    t0 = time.perf_counter()
    set_context("moment_ft_main", 198)
    with timed("moment_reset_for_finetune"):
        r.model_ft = r.cache.reset_for_finetune()
    ft_res = finetune_head(
        r.model_ft,
        _ds(values, labels, splits["fit"], STRIDE_FIT, r.dry_run, True),
        _ds(values, labels, splits["val"], STRIDE_EVAL, r.dry_run),
        values,
        splits["val"],
        FTConfig(
            max_epochs=r.max_epochs_main,
            batch_size=r.batch_ft,
            patience=3,
        ),
        device=r.device,
    )
    _put_frame("ft_history", pd.DataFrame(ft_res.history))
    m_ft = _moment_metrics(
        r.model_ft,
        values,
        labels,
        splits,
        series.anomaly,
        r.batch_inf,
        r.device,
        r.dry_run,
        "MOMENT_large_head_ft",
    )
    rows = list(r.metrics_main_rows)
    rows.append(m_ft)
    r.metrics_main_rows = rows
    _put_frame("metrics_main", pd.DataFrame(r.metrics_main_rows))
    r.timing_rows.append(
        {"stage": "moment_ft_main", "seconds": time.perf_counter() - t0}
    )
    _nb_save_test_scores_198()


def _nb_save_test_scores_198() -> None:
    """Сохраняет SE на test 198 для графиков ZS/FT в ноутбуке."""
    # Полные score на test нужны для plot_moment_scores_test в §5.
    r = NB_RUN
    assert r and r.ctx and r.model_zs and r.model_ft and r.bb
    values = r.ctx["values"]
    labels = r.ctx["labels"]
    splits = r.ctx["splits"]
    series = r.ctx["series"]
    test_sl = splits["test"]
    if r.dry_run:
        n_test = test_sl.stop - (test_sl.start or 0)
        rng = np.random.default_rng(42)
        _put_dict(
            "moment_test_scores_198",
            {
                "zs_se": rng.random(n_test).astype(np.float32),
                "ft_se": rng.random(n_test).astype(np.float32),
                "tau_zs": 0.5,
                "tau_ft": 0.5,
                "test_start": int(test_sl.start or 0),
            },
        )
        return
    tds = WindowDataset(values, labels, test_sl, STRIDE_EVAL)
    test_recon_zs = reconstruct_part(r.model_zs, tds, r.batch_inf, r.device)
    test_recon_ft = reconstruct_part(r.model_ft, tds, r.batch_inf, r.device)
    bb_scores = compute_baseline_scores(r.bb, values, splits["fit"])[test_sl]
    zs_scores = score_from_recon(values[test_sl], test_recon_zs, "se")
    ft_scores = score_from_recon(values[test_sl], test_recon_ft, "se")
    val_sl = splits["val"]
    val_ds = WindowDataset(values, labels, val_sl, STRIDE_EVAL)
    val_recon_zs = reconstruct_part(r.model_zs, val_ds, r.batch_inf, r.device)
    val_recon_ft = reconstruct_part(r.model_ft, val_ds, r.batch_inf, r.device)
    tau_zs = threshold_from_val(
        score_from_recon(values[val_sl], val_recon_zs, "se"), "max"
    )
    tau_ft = threshold_from_val(
        score_from_recon(values[val_sl], val_recon_ft, "se"), "max"
    )
    _put_dict(
        "moment_test_scores_198",
        {
            "zs_se": zs_scores.astype(np.float32),
            "ft_se": ft_scores.astype(np.float32),
            "tau_zs": float(tau_zs),
            "tau_ft": float(tau_ft),
            "test_start": int(test_sl.start or 0),
        },
    )
    r.sig_rows.extend(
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


def nb_stage6_panel() -> None:
    """§6: панель BB/ZS/FT и significance."""
    # На каждом uid: BB, ZS, FT с теми же сидами и эпохами панели.
    r = NB_RUN
    assert r and r.cache and r.bb
    panel_rows: list[dict] = []
    for uid in r.panel_ids:
        t_series = time.perf_counter()
        set_context(f"panel_{uid}", uid)
        p = prepare_series_context(uid, main_series=False)
        pv, plab, pspl, pan = (
            p["values"],
            p["labels"],
            p["splits"],
            p["series"].anomaly,
        )
        m_bb = evaluate_baseline_on_test(r.bb, pv, plab, pspl, pan, "max")
        m_bb.update(series_id=uid, method=r.bb, is_bb=1)
        panel_rows.append(m_bb)
        pzs = r.cache.reset_zero_shot()
        mpzs = _moment_metrics(
            pzs, pv, plab, pspl, pan, r.batch_inf, r.device, r.dry_run,
            "MOMENT_large_zero_shot",
        )
        mpzs["series_id"] = uid
        panel_rows.append(mpzs)
        pft = r.cache.reset_for_finetune()
        finetune_head(
            pft,
            _ds(pv, plab, pspl["fit"], STRIDE_FIT, r.dry_run, True),
            _ds(pv, plab, pspl["val"], STRIDE_EVAL, r.dry_run),
            pv,
            pspl["val"],
            FTConfig(max_epochs=r.max_epochs_panel, batch_size=r.batch_ft),
            checkpoint_name=f"moment_head_panel_{uid}.pt",
            device=r.device,
        )
        mpft = _moment_metrics(
            pft, pv, plab, pspl, pan, r.batch_inf, r.device, r.dry_run,
            "MOMENT_large_head_ft",
        )
        mpft["series_id"] = uid
        panel_rows.append(mpft)
        r.timing_rows.append(
            {
                "stage": f"panel_{uid}",
                "seconds": time.perf_counter() - t_series,
            }
        )
    r.panel_rows = panel_rows
    df_panel = pd.DataFrame(panel_rows)
    _put_frame("metrics_panel", df_panel)
    sig_rows = panel_paired_tests(df_panel, metric="auc_pr", bb_method=r.bb)
    for aux_metric in ("auc_roc", "adj_best_f1"):
        sig_rows.extend(
            panel_paired_tests(
                df_panel,
                metric=aux_metric,
                bb_method=r.bb,
                role="auxiliary",
                apply_holm=False,
            )
        )
    per_series = panel_per_series_deltas(df_panel, r.bb, metric="auc_pr")
    _put_frame("per_series_deltas", per_series)
    loo_df = panel_leave_one_out(df_panel, r.bb, metric="auc_pr")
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
    _put_frame(
        "sensitivity_loo",
        pd.concat([loo_df, pd.DataFrame(median_rows)], ignore_index=True),
    )
    r.sig_rows = list(sig_rows)
    _put_frame("significance", pd.DataFrame(r.sig_rows))


def nb_stage7_extended() -> None:
    """§7: сетка score×порог и auxiliary."""
    # Порядок как pipeline_full: extended_section7, затем auxiliary.
    r = NB_RUN
    assert r and r.ctx and r.cache
    values = r.ctx["values"]
    labels = r.ctx["labels"]
    splits = r.ctx["splits"]
    series = r.ctx["series"]

    def eval_fn(y, s, tau, adj_best_f1_value=None):
        """Обёртка evaluate_scores с границами аномалии 198."""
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
    if r.dry_run:
        ext_rows = [
            {
                "method": "dry_run",
                "score_kind": "se",
                "threshold_rule": "max",
                "selection_role": "primary_val_selected",
            }
        ]
        selected_rows = []
    else:
        ext_rows, selected_rows = run_extended_section7(
            values,
            labels,
            splits,
            series.anomaly,
            r.cache.reset_zero_shot(),
            r.model_ft,
            r.device,
            r.batch_inf,
            int(r.config["seed"]),
            eval_fn,
        )
    _put_frame("extended_score_threshold", pd.DataFrame(ext_rows))
    if selected_rows:
        _put_frame("extended_selected", pd.DataFrame(selected_rows))
    t1 = time.perf_counter()
    aux_res = run_section7_auxiliary(
        values,
        labels,
        splits,
        series.anomaly,
        r.model_zs if not r.dry_run else None,
        r.model_ft if not r.dry_run else None,
        r.device,
        r.batch_inf,
        r.config,
        r.panel_ids,
        eval_fn,
        results_dir=NOTEBOOK_SCRATCH,
        dry_run=r.dry_run,
    )
    _put_frame("working_point", aux_res["working"])
    if isinstance(aux_res.get("extended"), pd.DataFrame):
        _put_frame("extended_auxiliary", aux_res["extended"])
    elif aux_res.get("extended") is not None:
        NOTEBOOK_ARTIFACTS["extended_groups"] = aux_res["extended"]
    if not r.dry_run and selected_rows:
        enrich_working_point_section7(NOTEBOOK_SCRATCH, selected_rows)
    r.timing_rows.append(
        {"stage": "extended_section7", "seconds": time.perf_counter() - t0},
    )
    r.timing_rows.append(
        {"stage": "section7_auxiliary", "seconds": time.perf_counter() - t1}
    )


def nb_stage8_finalize() -> dict:
    """§8: тайминг и config_sha256 (конец)."""
    # Финальные артефакты: тайминг стадий и config_sha256 после прогона.
    r = NB_RUN
    assert r
    actual = time.perf_counter() - r.run_start_perf
    _put_frame("full_run_timing", pd.DataFrame(r.timing_rows))
    budget = {
        "actual_seconds": actual,
        "actual_minutes": actual / 60.0,
        "run_start_utc": r.run_start_utc,
        "run_end_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": r.dry_run,
    }
    _put_dict("run_budget_summary", budget)
    manifest = {
        "config_sha256": verify_config_sha256(r.config),
        "actual_seconds": actual,
        "dry_run": r.dry_run,
    }
    _put_dict("run_manifest", manifest)
    return NOTEBOOK_ARTIFACTS