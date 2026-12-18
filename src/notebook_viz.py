"""Визуализации для сдаточного ноутбука UCR + MOMENT."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    MAIN_FIT_END,
    MAIN_VAL_END,
    PANEL_SERIES_IDS,
    RESULTS_DIR,
    STRIDE_EVAL,
    STRIDE_FIT,
)
from src.moment_model import reconstruct_part
from src.preprocess import fit_scaler, transform_series
from src.scores import score_from_recon
from src.series_period import estimate_period_acf
from src.ucr import load_ucr_series, make_splits
from src.windows import WindowDataset

# Функции только для отрисовки и сводных таблиц сдачного ноутбука.


def _anomaly_spans(
    ax, seg_lab: np.ndarray, t: np.ndarray, *, y_min: float, y_max: float
) -> None:
    """Закрашивает участки с меткой аномалии на оси."""
    # Бинарная маска меток для поиска непрерывных интервалов.
    in_anom = seg_lab.astype(bool)
    if not in_anom.any():
        return
    # Границы сегментов: 0→1 старт, 1→0 конец по индексу t.
    changes = np.diff(in_anom.astype(np.int8), prepend=0)
    starts = np.where(changes == 1)[0]
    ends = np.where(np.diff(in_anom.astype(np.int8), append=0) == -1)[0]
    for s_i, e_i in zip(starts, ends):
        ax.axvspan(t[s_i], t[min(e_i, len(t) - 1)], color="red", alpha=0.18)


def eda_panel_summary_table() -> pd.DataFrame:
    """Сводная таблица EDA по 8 рядам панели."""
    # По каждому uid: splits, аномалии на test, оценка периода по ACF fit.
    rows = []
    for uid in PANEL_SERIES_IDS:
        s = load_ucr_series(uid=uid)
        # У ряда 198 — протокольное разбиение main_series.
        main = uid == 198
        splits = make_splits(s, main_series=main)
        fit_len = splits["fit"].stop - (splits["fit"].start or 0)
        test_sl = splits["test"]
        test_len = test_sl.stop - (test_sl.start or 0)
        # Считаем аномальные точки только на test-срезе.
        test_anom = int(s.labels[test_sl].sum())
        period = estimate_period_acf(s.values[splits["fit"]], 10, 5000)
        rows.append(
            {
                "series_id": uid,
                "length": len(s.values),
                "train_end": s.train_end,
                "anomaly_points": int(s.labels.sum()),
                "anomaly_frac_pct": 100.0 * s.labels.sum() / len(s.labels),
                "test_anomaly_points": test_anom,
                "test_anomaly_frac_pct": 100.0 * test_anom / max(test_len, 1),
                "fit_points": fit_len,
                "acf_period_est": period,
                "sha256_ok": True,
            }
        )
    return pd.DataFrame(rows)


def eda_data_quality_table() -> pd.DataFrame:
    """Проверки качества данных по fit-части восьми рядов панели."""
    # NaN/inf, плато, выбросы по z-score и IQR на fit-срезе.
    rows = []
    for uid in PANEL_SERIES_IDS:
        s = load_ucr_series(uid=uid)
        main = uid == 198
        splits = make_splits(s, main_series=main)
        x = s.values[splits["fit"]].astype(np.float64)
        n = len(x)
        # Пропуски и бесконечности на fit (до скейлинга в пайплайне).
        nan_n = int(np.isnan(x).sum())
        inf_n = int(np.isinf(x).sum())
        dup_run = int(np.sum(np.diff(x) == 0))
        const_frac = float(dup_run / max(n - 1, 1))
        mu, sigma = float(np.mean(x)), float(np.std(x))
        if sigma < 1e-12:
            z_out = 0.0
        else:
            # Доля точек за пределами |z|>5 относительно fit.
            z_out = float(np.mean(np.abs((x - mu) / sigma) > 5.0))
        q1, q3 = np.percentile(x, [25, 75])
        iqr = q3 - q1
        if iqr < 1e-12:
            iqr_out = 0.0
        else:
            low, high = q1 - 3 * iqr, q3 + 3 * iqr
            # Классические выбросы по правилу 3·IQR.
            iqr_out = float(np.mean((x < low) | (x > high)))
        rows.append(
            {
                "series_id": uid,
                "fit_n": n,
                "nan_n": nan_n,
                "inf_n": inf_n,
                "const_adjacent_frac": const_frac,
                "outlier_frac_z5": z_out,
                "outlier_frac_iqr3": iqr_out,
                "mean": mu,
                "std": sigma,
                "min": float(np.min(x)),
                "max": float(np.max(x)),
            }
        )
    return pd.DataFrame(rows)


def window_tensor_summary_198() -> pd.DataFrame:
    """Формы окон и доля единиц в input_mask для ряда 198."""
    # fit/val/test с разным stride; средняя доля единиц в input_mask по окнам.
    s = load_ucr_series(uid=198)
    splits = make_splits(s, main_series=True)
    # Как в обучении: scaler только по fit, затем transform всего ряда.
    scaler = fit_scaler(s.values, splits["fit"])
    values = transform_series(s.values, scaler)
    rows = []
    for part_name, sl, stride in (
        ("fit", splits["fit"], STRIDE_FIT),
        ("val", splits["val"], STRIDE_EVAL),
        ("test", splits["test"], STRIDE_EVAL),
    ):
        ds = WindowDataset(values, s.labels, sl, stride=stride)
        n_win = len(ds)
        mask_fracs = []
        x_shapes = set()
        # Сводим статистику input_mask по всем окнам части.
        for j in range(n_win):
            x, mask, _, _ = ds[j]
            x_shapes.add(tuple(x.shape))
            mask_fracs.append(float(mask.mean()))
        rows.append(
            {
                "part": part_name,
                "n_windows": n_win,
                "x_shape": str(
                    x_shapes.pop() if len(x_shapes) == 1 else x_shapes
                ),
                "input_mask_mean_frac": float(np.mean(mask_fracs)),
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
    # Глобальный интервал UCR-аномалии для подсветки на графике.
    a0, a1 = anomaly
    ax.axvspan(a0, a1, color="red", alpha=0.15, label="аномалия")
    ax.axvline(MAIN_FIT_END, color="green", ls="--", lw=1, label="конец fit")
    ax.axvline(MAIN_VAL_END, color="orange", ls="--", lw=1, label="конец val")
    ax.set_title("Ряд 198 tiltAPB2: разбиение без утечек")
    ax.set_xlabel("индекс точки")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    if save_path:
        # Опциональный экспорт в файл results/.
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
    # Двухосевой график: score с τ и заливка метки аномалии на test.
    fig, ax = plt.subplots(figsize=(12, 3))
    sl = test_slice
    x = np.arange(sl.start, sl.stop)
    # Метка аномалии в координатах тестового скор-вектора.
    lab = np.zeros(len(scores), dtype=np.int64)
    a0, a1 = anomaly
    lab[max(0, a0 - sl.start) : min(len(lab), a1 - sl.start + 1)] = 1
    ax.plot(x, scores, lw=0.6, color="purple", label="score")
    # Горизонталь — порог τ, подобранный на val (max).
    ax.axhline(tau, color="gray", ls=":", label=f"τ={tau:.4f}")
    _anomaly_spans(
        ax,
        lab,
        np.arange(len(scores)),
        y_min=float(scores.min()),
        y_max=float(scores.max()),
    )
    # Правая ось: бинарная метка для сравнения с score.
    ax2 = ax.twinx()
    ax2.fill_between(
        x, 0, lab, color="orange", alpha=0.2, step="mid", label="метка"
    )
    ax2.set_ylim(-0.05, 1.05)
    ax2.set_yticks([0, 1])
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(
        lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8
    )
    ax.set_title(title)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
    return fig


def plot_moment_scores_test(
    values: np.ndarray,
    scores: np.ndarray,
    test_slice: slice,
    labels: np.ndarray,
    anomaly: tuple[int, int],
    tau: float,
    title: str,
    save_path: Path | None = None,
) -> plt.Figure:
    """Скор MOMENT (SE) на тесте с меткой аномалии и порогом val-max."""
    # Тот же макет, что у бейзлайна; labels не рисуем отдельно.
    return plot_baseline_scores_test(
        values,
        scores,
        test_slice,
        anomaly,
        tau,
        title,
        save_path,
    )


def plot_reconstruction_windows(
    model,
    values: np.ndarray,
    labels: np.ndarray,
    test_slice: slice,
    device: str,
    window_starts: Sequence[int],
    save_path: Path | None = None,
) -> plt.Figure:
    """Панель окон: наблюдение, реконструкция, score SE с метками аномалии."""
    # До четырёх окон вокруг заданных стартов: x, recon, SE и score+метка.
    ds = WindowDataset(values, labels, test_slice, stride=512)
    # Полная реконструкция test по окнам MOMENT (батч на GPU).
    recon = reconstruct_part(model, ds, batch_size=16, device=device)
    test_x = values[test_slice]
    test_lab = labels[test_slice]
    scores = score_from_recon(test_x, recon, "se")

    # Не больше четырёх строк панели на один рисунок.
    n_panels = min(4, len(window_starts))
    fig, axes = plt.subplots(n_panels, 4, figsize=(14, 2.5 * n_panels))
    if n_panels == 1:
        axes = np.array([axes])
    for i, w_start in enumerate(window_starts[:n_panels]):
        # Сдвиг глобального старта окна в локальные индексы test.
        local = w_start - test_slice.start
        local = max(0, min(local, len(test_x) - 512))
        seg_x = test_x[local : local + 512]
        seg_r = recon[local : local + 512]
        seg_s = scores[local : local + 512]
        seg_lab = test_lab[local : local + 512]
        t = np.arange(512)
        # Общий диапазон Y для колонок x и recon.
        ylo, yhi = float(min(seg_x.min(), seg_r.min())), float(
            max(seg_x.max(), seg_r.max())
        )

        axes[i, 0].plot(t, seg_x, lw=0.8, color="steelblue")
        _anomaly_spans(axes[i, 0], seg_lab, t, y_min=ylo, y_max=yhi)
        axes[i, 0].set_title(f"окно {w_start}: x", fontsize=9)

        axes[i, 1].plot(t, seg_r, lw=0.8, color="green")
        _anomaly_spans(axes[i, 1], seg_lab, t, y_min=ylo, y_max=yhi)
        axes[i, 1].set_title("реконструкция", fontsize=9)

        # Третья колонка: SE по точкам окна.
        axes[i, 2].plot(t, seg_s, lw=0.8, color="crimson")
        _anomaly_spans(
            axes[i, 2],
            seg_lab,
            t,
            y_min=float(seg_s.min()),
            y_max=float(seg_s.max()),
        )
        axes[i, 2].set_title("score SE", fontsize=9)

        # Четвёртая колонка: score и метка на двух осях.
        ax_s = axes[i, 3]
        ax_s.plot(t, seg_s, lw=0.8, color="crimson", label="score SE")
        _anomaly_spans(
            ax_s,
            seg_lab,
            t,
            y_min=float(seg_s.min()),
            y_max=float(seg_s.max()),
        )
        ax_l = ax_s.twinx()
        ax_l.fill_between(
            t,
            0,
            seg_lab,
            color="orange",
            alpha=0.35,
            step="mid",
            label="метка",
        )
        ax_l.set_ylim(-0.05, 1.05)
        ax_l.set_yticks([0, 1])
        lines1, lab1 = ax_s.get_legend_handles_labels()
        lines2, lab2 = ax_l.get_legend_handles_labels()
        ax_s.legend(
            lines1 + lines2, lab1 + lab2, fontsize=7, loc="upper right"
        )
        ax_s.set_title("score + метка", fontsize=9)

    fig.suptitle("Реконструкция MOMENT на тестовых окнах")
    fig.tight_layout()
    if save_path:
        # PNG для вставки в ноутбук сдачи.
        fig.savefig(save_path, dpi=120)
    return fig


def plot_reconstruction_windows_demo(
    values: np.ndarray,
    labels: np.ndarray,
    test_slice: slice,
    window_starts: Sequence[int],
    save_path: Path | None = None,
) -> plt.Figure:
    """Демо-панель без GPU: реконструкция = ряд + шум, score = |x-r|."""
    # Синтетическая реконструкция на CPU для проверки вёрстки графиков.
    test_x = values[test_slice]
    test_lab = labels[test_slice]
    rng = np.random.default_rng(42)
    # Имитация ошибки реконструкции без загрузки весов.
    recon = test_x + rng.normal(0, 0.05, size=test_x.shape)
    scores = score_from_recon(test_x, recon, "se")

    n_panels = min(4, len(window_starts))
    fig, axes = plt.subplots(n_panels, 4, figsize=(14, 2.5 * n_panels))
    if n_panels == 1:
        axes = np.array([axes])
    for i, w_start in enumerate(window_starts[:n_panels]):
        local = max(0, min(w_start - test_slice.start, len(test_x) - 512))
        # Фиксированная длина окна 512, как у WindowDataset.
        seg_x = test_x[local : local + 512]
        seg_r = recon[local : local + 512]
        seg_s = scores[local : local + 512]
        seg_lab = test_lab[local : local + 512]
        t = np.arange(512)
        # Первые три колонки: кривые без отдельной правой оси.
        for col, (seg, color, ttl) in enumerate(
            (
                (seg_x, "steelblue", "x"),
                (seg_r, "green", "реконструкция"),
                (seg_s, "crimson", "score SE"),
            )
        ):
            axes[i, col].plot(t, seg, lw=0.8, color=color)
            _anomaly_spans(
                axes[i, col],
                seg_lab,
                t,
                y_min=float(seg.min()),
                y_max=float(seg.max()),
            )
            axes[i, col].set_title(ttl, fontsize=9)
        ax_s = axes[i, 3]
        ax_s.plot(t, seg_s, lw=0.8, color="crimson")
        _anomaly_spans(
            ax_s,
            seg_lab,
            t,
            y_min=float(seg_s.min()),
            y_max=float(seg_s.max()),
        )
        ax_l = ax_s.twinx()
        ax_l.fill_between(
            t, 0, seg_lab, color="orange", alpha=0.35, step="mid"
        )
        ax_s.set_title("score + метка", fontsize=9)
    # Заголовок отличает CPU-демо от GPU-прогона.
    fig.suptitle("Демо: панели реконструкции (CPU)")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
    return fig


def plot_ft_history(
    csv_path: Path | None = None, save_path: Path | None = None
) -> plt.Figure:
    """Кривые train_loss и val_mse по эпохам."""
    path = csv_path or RESULTS_DIR / "ft_history.csv"
    df = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(8, 4))
    # Лог finetune_head: train_loss и val_mse по эпохам.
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
    # Три метода панели: ZS, FT и выбранный бейзлайн B2.
    methods = [
        "MOMENT_large_zero_shot",
        "MOMENT_large_head_ft",
        "B2_isolation_forest",
    ]
    pivot = df_panel.pivot(
        index="series_id", columns="method", values="auc_pr"
    )
    # Только методы, присутствующие в metrics_panel.csv.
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
    # Прокси к общему шаблону test-score + τ.
    return plot_baseline_scores_test(
        values, scores, test_slice, anomaly, tau, title, save_path
    )


def notebook_demo_plots_cpu() -> None:
    """Быстрая отрисовка на CPU для проверки синтаксиса (без GPU-прогона)."""
    # Контекст 198 и сохранение демо-PNG в RESULTS_DIR.
    from src.pipeline_main import prepare_series_context

    ctx = prepare_series_context(198, main_series=True)
    # 1) Разбиение ряда 198 на fit/val/test.
    plot_series_198_splits(
        ctx["values"],
        ctx["labels"],
        ctx["series"].anomaly,
        save_path=RESULTS_DIR / "_notebook_demo_series198.png",
    )
    a0, _ = ctx["series"].anomaly
    # Старты окон вокруг известной аномалии UCR.
    starts = [a0 - 256, a0, a0 + 256, a0 + 512]
    plot_reconstruction_windows_demo(
        ctx["values"],
        ctx["labels"],
        ctx["splits"]["test"],
        starts,
        save_path=RESULTS_DIR / "_notebook_demo_recon_panels.png",
    )
    rng = np.random.default_rng(0)
    # 3) Синтетический score и порог по max на «val»-длине.
    fake_scores = rng.exponential(
        0.1, size=ctx["splits"]["test"].stop - ctx["splits"]["test"].start
    )
    plot_moment_scores_test(
        ctx["values"],
        fake_scores,
        ctx["splits"]["test"],
        ctx["labels"],
        ctx["series"].anomaly,
        tau=float(
            np.max(
                fake_scores[
                    ctx["splits"]["val"].stop - ctx["splits"]["val"].start :
                ]
            )
        ),
        title="Демо: FT score на тесте",
        save_path=RESULTS_DIR / "_notebook_demo_ft_scores.png",
    )
    # Освобождаем фигуры после серии savefig.
    plt.close("all")
