# @title §1: разметка аномалий на графике
def _anomaly_spans(
    ax, seg_lab: np.ndarray, t: np.ndarray, *, y_min: float, y_max: float
) -> None:
    """Закрашивает участки с меткой аномалии на оси."""
    in_anom = seg_lab.astype(bool)
    if not in_anom.any():
        return
    changes = np.diff(in_anom.astype(np.int8), prepend=0)
    starts = np.where(changes == 1)[0]
    ends = np.where(np.diff(in_anom.astype(np.int8), append=0) == -1)[0]
    for s_i, e_i in zip(starts, ends):
        ax.axvspan(t[s_i], t[min(e_i, len(t) - 1)], color="red", alpha=0.18)


def eda_panel_summary_table() -> pd.DataFrame:
    """Сводная таблица EDA по 8 рядам панели."""
    rows = []
    for uid in PANEL_SERIES_IDS:
        s = load_ucr_series(uid=uid)
        main = uid == 198
        splits = make_splits(s, main_series=main)
        fit_len = splits["fit"].stop - (splits["fit"].start or 0)
        test_sl = splits["test"]
        test_len = test_sl.stop - (test_sl.start or 0)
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
    rows = []
    for uid in PANEL_SERIES_IDS:
        s = load_ucr_series(uid=uid)
        main = uid == 198
        splits = make_splits(s, main_series=main)
        x = s.values[splits["fit"]].astype(np.float64)
        n = len(x)
        nan_n = int(np.isnan(x).sum())
        inf_n = int(np.isinf(x).sum())
        dup_run = int(np.sum(np.diff(x) == 0))
        const_frac = float(dup_run / max(n - 1, 1))
        mu, sigma = (float(np.mean(x)), float(np.std(x)))
        if sigma < 1e-12:
            z_out = 0.0
        else:
            z_out = float(np.mean(np.abs((x - mu) / sigma) > 5.0))
        q1, q3 = np.percentile(x, [25, 75])
        iqr = q3 - q1
        if iqr < 1e-12:
            iqr_out = 0.0
        else:
            low, high = (q1 - 3 * iqr, q3 + 3 * iqr)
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
    s = load_ucr_series(uid=198)
    splits = make_splits(s, main_series=True)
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
    values: np.ndarray, labels: np.ndarray, anomaly: tuple[int, int]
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
    return fig



def plot_baseline_scores_test(
    values: np.ndarray,
    scores: np.ndarray,
    test_slice: slice,
    anomaly: tuple[int, int],
    tau: float,
    title: str,
) -> plt.Figure:
    """Скор бейзлайна на тесте с порогом."""
    fig, ax = plt.subplots(figsize=(12, 3))
    sl = test_slice
    x = np.arange(sl.start, sl.stop)
    lab = np.zeros(len(scores), dtype=np.int64)
    a0, a1 = anomaly
    lab[max(0, a0 - sl.start) : min(len(lab), a1 - sl.start + 1)] = 1
    ax.plot(x, scores, lw=0.6, color="purple", label="score")
    ax.axhline(tau, color="gray", ls=":", label=f"τ={tau:.4f}")
    _anomaly_spans(
        ax,
        lab,
        x,
        y_min=float(scores.min()),
        y_max=float(scores.max()),
    )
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
    return fig


def plot_moment_scores_test(
    values: np.ndarray,
    scores: np.ndarray,
    test_slice: slice,
    labels: np.ndarray,
    anomaly: tuple[int, int],
    tau: float,
    title: str,
) -> plt.Figure:
    """Скор MOMENT (SE) на тесте с меткой аномалии и порогом val-max."""
    return plot_baseline_scores_test(
        values, scores, test_slice, anomaly, tau, title
    )
