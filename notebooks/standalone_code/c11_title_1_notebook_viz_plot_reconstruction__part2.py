# @title §1: визуализация рядов и панели AUC-PR (продолжение)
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
