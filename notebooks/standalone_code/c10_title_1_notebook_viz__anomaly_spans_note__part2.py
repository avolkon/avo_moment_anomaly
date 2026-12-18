# @title §1: разметка аномалий на графике (продолжение)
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
