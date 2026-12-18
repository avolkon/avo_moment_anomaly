# @title §1: визуализация рядов и панели AUC-PR
def plot_reconstruction_windows(
    model,
    values: np.ndarray,
    labels: np.ndarray,
    test_slice: slice,
    device: str,
    window_starts: Sequence[int],
) -> plt.Figure:
    """Панель окон: наблюдение, реконструкция, score SE с метками аномалии."""
    ds = WindowDataset(values, labels, test_slice, stride=512)
    recon = reconstruct_part(model, ds, batch_size=16, device=device)
    test_x = values[test_slice]
    test_lab = labels[test_slice]
    scores = score_from_recon(test_x, recon, "se")
    n_panels = min(4, len(window_starts))
    fig, axes = plt.subplots(n_panels, 4, figsize=(14, 2.5 * n_panels))
    if n_panels == 1:
        axes = np.array([axes])
    for i, w_start in enumerate(window_starts[:n_panels]):
        local = w_start - test_slice.start
        local = max(0, min(local, len(test_x) - 512))
        seg_x = test_x[local : local + 512]
        seg_r = recon[local : local + 512]
        seg_s = scores[local : local + 512]
        seg_lab = test_lab[local : local + 512]
        t = np.arange(512)
        ylo, yhi = (
            float(min(seg_x.min(), seg_r.min())),
            float(max(seg_x.max(), seg_r.max())),
        )
        axes[i, 0].plot(t, seg_x, lw=0.8, color="steelblue")
        _anomaly_spans(axes[i, 0], seg_lab, t, y_min=ylo, y_max=yhi)
        axes[i, 0].set_title(f"окно {w_start}: x", fontsize=9)
        axes[i, 1].plot(t, seg_r, lw=0.8, color="green")
        _anomaly_spans(axes[i, 1], seg_lab, t, y_min=ylo, y_max=yhi)
        axes[i, 1].set_title("реконструкция", fontsize=9)
        axes[i, 2].plot(t, seg_s, lw=0.8, color="crimson")
        _anomaly_spans(
            axes[i, 2],
            seg_lab,
            t,
            y_min=float(seg_s.min()),
            y_max=float(seg_s.max()),
        )
        axes[i, 2].set_title("score SE", fontsize=9)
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
    return fig


def plot_reconstruction_windows_demo(
    values: np.ndarray,
    labels: np.ndarray,
    test_slice: slice,
    window_starts: Sequence[int],
) -> plt.Figure:
    """Демо-панель без GPU: реконструкция = ряд + шум, score = |x-r|."""
    test_x = values[test_slice]
    test_lab = labels[test_slice]
    rng = np.random.default_rng(42)
    recon = test_x + rng.normal(0, 0.05, size=test_x.shape)
    scores = score_from_recon(test_x, recon, "se")
    n_panels = min(4, len(window_starts))
    fig, axes = plt.subplots(n_panels, 4, figsize=(14, 2.5 * n_panels))
    if n_panels == 1:
        axes = np.array([axes])
    for i, w_start in enumerate(window_starts[:n_panels]):
        local = max(0, min(w_start - test_slice.start, len(test_x) - 512))
        seg_x = test_x[local : local + 512]
        seg_r = recon[local : local + 512]
        seg_s = scores[local : local + 512]
        seg_lab = test_lab[local : local + 512]
        t = np.arange(512)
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
    fig.suptitle("Демо: панели реконструкции (CPU)")
    fig.tight_layout()
    return fig



def plot_panel_aucpr_bars(df_panel: pd.DataFrame) -> plt.Figure:
    """Столбчатая диаграмма AUC-PR по рядам панели."""
    methods = [
        "MOMENT_large_zero_shot",
        "MOMENT_large_head_ft",
        "B2_isolation_forest",
    ]
    pivot = df_panel.pivot(
        index="series_id", columns="method", values="auc_pr"
    )
    cols = [m for m in methods if m in pivot.columns]
    fig, ax = plt.subplots(figsize=(10, 4))
    pivot[cols].plot(kind="bar", ax=ax)
    ax.set_title("AUC-PR на тесте по рядам панели")
    ax.set_ylabel("AUC-PR")
    fig.tight_layout()
    return fig


def plot_working_point_scores(
    values: np.ndarray,
    scores: np.ndarray,
    test_slice: slice,
    anomaly: tuple[int, int],
    tau: float,
    title: str,
) -> plt.Figure:
    """График выбранного score и порога (рабочая точка раздела 7)."""
    return plot_baseline_scores_test(
        values, scores, test_slice, anomaly, tau, title
    )


def notebook_demo_plots_cpu() -> None:
    """Быстрая отрисовка на CPU для проверки синтаксиса (без GPU-прогона)."""
    ctx = prepare_series_context(198, main_series=True)
    plot_series_198_splits(ctx["values"], ctx["labels"], ctx["series"].anomaly)
    a0, _ = ctx["series"].anomaly
    starts = [a0 - 256, a0, a0 + 256, a0 + 512]
    plot_reconstruction_windows_demo(
        ctx["values"], ctx["labels"], ctx["splits"]["test"], starts
    )
    rng = np.random.default_rng(0)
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
    )
    plt.close("all")
