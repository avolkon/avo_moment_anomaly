# @title §6: статистика панели (продолжение 3)
def paired_window_bootstrap(
    y: np.ndarray,
    s_a: np.ndarray,
    s_b: np.ndarray,
    window_owners: np.ndarray,
    metric_fn: Callable,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Стратифицированный бутстрэп по окнам-владельцам."""
    rng = np.random.default_rng(seed)
    unique_wins = np.unique(window_owners)
    win_labels = []
    for w in unique_wins:
        mask = window_owners == w
        win_labels.append(int(np.any(y[mask] > 0)))
    win_labels = np.asarray(win_labels)
    anom_idx = np.where(win_labels == 1)[0]
    norm_idx = np.where(win_labels == 0)[0]

    def metric_from_windows(win_ids):
        """Считает метрику на объединении точек выбранных окон."""
        pts = np.zeros(len(y), dtype=bool)
        for wid in win_ids:
            pts |= window_owners == unique_wins[wid]
        return (metric_fn(y[pts], s_a[pts]), metric_fn(y[pts], s_b[pts]))

    deltas = []
    for _ in range(n_boot):
        ba = (
            rng.choice(anom_idx, size=len(anom_idx), replace=True)
            if len(anom_idx)
            else np.array([], dtype=int)
        )
        bn = rng.choice(norm_idx, size=len(norm_idx), replace=True)
        sel = np.concatenate([ba, bn])
        ma, mb = metric_from_windows(sel)
        deltas.append(ma - mb)
    deltas = np.asarray(deltas)
    mean_d = float(np.mean(deltas))
    p_boot = 2 * min(float(np.mean(deltas <= 0)), float(np.mean(deltas > 0)))
    p_bound = p_boot
    p_note = ""
    if p_boot == 0.0:
        p_bound = 2.0 / n_boot
        p_note = f"p==0; upper_bound_two_sided_2_over_B={p_bound}"
    return {
        "delta": mean_d,
        "ci_low": float(np.quantile(deltas, 0.025)),
        "ci_high": float(np.quantile(deltas, 0.975)),
        "p_boot": p_boot,
        "p_value_bound": p_bound,
        "p_value_note": p_note,
    }
