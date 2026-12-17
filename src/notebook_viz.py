"""Визуализации для сдаточного ноутбука UCR + MOMENT."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import MAIN_FIT_END, MAIN_VAL_END, PANEL_SERIES_IDS, RESULTS_DIR
from src.moment_model import load_moment_model, reconstruct_part
from src.scores import score_from_recon
from src.series_period import estimate_period_acf
from src.ucr import load_ucr_series, make_splits
from src.windows import WindowDataset


def eda_panel_summary_table() -> pd.DataFrame:
    """Сводная таблица EDA по 8 рядам панели."""
    rows = []
    for uid in PANEL_SERIES_IDS:
        s = load_ucr_series(uid=uid)
        main = uid == 198
        splits = make_splits(s, main_series=main)
        fit_len = splits["fit"].stop - (splits["fit"].start or 0)
        period = estimate_period_acf(s.values[splits["fit"]], 10, 5000)
        rows.append(
            {
                "series_id": uid,
                "length": len(s.values),
                "train_end": s.train_end,
                "anomaly_points": int(s.labels.sum()),
                "anomaly_frac_pct": 100.0 * s.labels.sum() / len(s.labels),
                "fit_points": fit_len,
                "acf_period_est": period,
                "sha256_ok": True,
            }
        )
    return pd.DataFrame(rows)


def plot_series_198_splits(
    values: np.ndarray,
    labels: np.ndarray,
    anomaly: tuple[int, int],
    save_path: Path | None = None,
) -> plt.Figure:
    """График ряда 198 с границами fit/val/test и аномалией."""
    fig, ax = plt.subplots(figsize=(14, 4))
    x = np.arange(len(values))
    ax.plot(x, values, lw=0.5, color="steelblue", label="ряд (scaled)")
    a0, a1 = anomaly
    ax.axvspan(a0, a1, color="red", alpha=0.15, label="аномалия")
    ax.axvline(MAIN_FIT_END, color="green", ls="--", lw=1, label="конец fit")
    ax.axvline(MAIN_VAL_END, color="orange", ls="--", lw=1, label="конец val")
    ax.set_title("Ряд 198 tiltAPB2: разбиение без утечек")
    ax.set_xlabel("индекс точки")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
    return fig


def plot_baseline_scores_test(
    values: np.ndarray,
    scores: np.ndarray,
    test_slice: slice,
    anomaly: tuple[int, int],
    tau: float,
    title: str,
    save_path: Path | None = None,
) -> plt.Figure:
    """Скор бейзлайна на тесте с порогом."""
    fig, ax = plt.subplots(figsize=(12, 3))
    sl = test_slice
    x = np.arange(sl.start, sl.stop)
    ax.plot(x, scores, lw=0.6, color="purple")
    ax.axhline(tau, color="gray", ls=":", label=f"τ={tau:.4f}")
    a0, a1 = anomaly
    ax.axvspan(a0, a1, color="red", alpha=0.12)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
    return fig


def plot_reconstruction_windows(
    model,
    values: np.ndarray,
    labels: np.ndarray,
    test_slice: slice,
    device: str,
    window_starts: Sequence[int],
    save_path: Path | None = None,
) -> plt.Figure:
    """Панель окон: наблюдение, реконструкция, ошибка (SE)."""
    ds = WindowDataset(values, labels, test_slice, stride=512)
    recon = reconstruct_part(model, ds, batch_size=16, device=device)
    test_x = values[test_slice]
    scores = score_from_recon(test_x, recon, "se")

    n_panels = min(4, len(window_starts))
    fig, axes = plt.subplots(n_panels, 3, figsize=(12, 2.5 * n_panels))
    if n_panels == 1:
        axes = np.array([axes])
    for i, w_start in enumerate(window_starts[:n_panels]):
        local = w_start - test_slice.start
        local = max(0, min(local, len(test_x) - 512))
        seg_x = test_x[local : local + 512]
        seg_r = recon[local : local + 512]
        seg_s = scores[local : local + 512]
        t = np.arange(512)
        axes[i, 0].plot(t, seg_x, lw=0.8)
        axes[i, 0].set_title(f"окно {w_start}: x", fontsize=9)
        axes[i, 1].plot(t, seg_r, lw=0.8, color="green")
        axes[i, 1].set_title("реконструкция", fontsize=9)
        axes[i, 2].plot(t, seg_s, lw=0.8, color="crimson")
        axes[i, 2].set_title("score SE", fontsize=9)
    fig.suptitle("Реконструкция MOMENT на тестовых окнах")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
    return fig


def plot_ft_history(csv_path: Path | None = None, save_path: Path | None = None) -> plt.Figure:
    """Кривые train_loss и val_mse по эпохам."""
    path = csv_path or RESULTS_DIR / "ft_history.csv"
    df = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(df["epoch"], df["train_loss"], label="train_loss")
    ax.plot(df["epoch"], df["val_mse"], label="val_mse")
    ax.set_xlabel("эпоха")
    ax.set_ylabel("loss / MSE")
    ax.set_title("Обучение головы MOMENT-large (ряд 198)")
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
    return fig


def plot_panel_aucpr_bars(
    df_panel: pd.DataFrame,
    save_path: Path | None = None,
) -> plt.Figure:
    """Столбчатая диаграмма AUC-PR по рядам панели."""
    methods = ["MOMENT_large_zero_shot", "MOMENT_large_head_ft", "B2_isolation_forest"]
    pivot = df_panel.pivot(index="series_id", columns="method", values="auc_pr")
    cols = [m for m in methods if m in pivot.columns]
    fig, ax = plt.subplots(figsize=(10, 4))
    pivot[cols].plot(kind="bar", ax=ax)
    ax.set_title("AUC-PR на тесте по рядам панели")
    ax.set_ylabel("AUC-PR")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
    return fig


def plot_working_point_scores(
    values: np.ndarray,
    scores: np.ndarray,
    test_slice: slice,
    anomaly: tuple[int, int],
    tau: float,
    title: str,
    save_path: Path | None = None,
) -> plt.Figure:
    """График выбранного score и порога (рабочая точка раздела 7)."""
    return plot_baseline_scores_test(
        values, scores, test_slice, anomaly, tau, title, save_path
    )


def notebook_demo_plots_cpu() -> None:
    """Быстрая отрисовка на CPU для проверки синтаксиса (без полного GPU-прогона)."""
    from src.pipeline_main import prepare_series_context

    ctx = prepare_series_context(198, main_series=True)
    plot_series_198_splits(
        ctx["values"], ctx["labels"], ctx["series"].anomaly,
        save_path=RESULTS_DIR / "_notebook_demo_series198.png",
    )
    plt.close("all")