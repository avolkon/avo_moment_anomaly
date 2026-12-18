# @title lib — statistics_holm_correction_statistics_bo
def holm_correction(p_values: list[float], alpha: float = 0.05) -> list[float]:
    """Поправка Холма для семейства гипотез."""
    m = len(p_values)
    order = np.argsort(p_values)
    sorted_p = np.array(p_values)[order]
    corrected = np.zeros(m, dtype=np.float64)
    for i, p in enumerate(sorted_p):
        corrected[i] = min(1.0, p * (m - i))
    for i in range(1, m):
        corrected[i] = max(corrected[i], corrected[i - 1])
    out = np.zeros(m)
    out[order] = corrected
    return [float(x) for x in out]


def bootstrap_mean_delta(
    deltas: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> dict[str, float]:
    """Бутстрэп 95% ДИ для среднего разности метрик по рядам."""
    rng = np.random.default_rng(seed)
    deltas = np.asarray(deltas, dtype=np.float64)
    mean_d = float(np.mean(deltas))
    boots = []
    for _ in range(n_boot):
        sample = rng.choice(deltas, size=len(deltas), replace=True)
        boots.append(np.mean(sample))
    boots = np.asarray(boots)
    return {
        "delta": mean_d,
        "ci_low": float(np.quantile(boots, 0.025)),
        "ci_high": float(np.quantile(boots, 0.975)),
    }


def _ci_excludes_zero(ci_low: float, ci_high: float) -> bool:
    """True, если 95% ДИ не пересекает ноль (значимость дельты)."""
    return ci_low > 0 or ci_high < 0


def _paired_row(
    level: str,
    comp_name: str,
    metric: str,
    delta: np.ndarray,
    role: str,
    alpha: float,
    seed: int,
    holm_p: float | None = None,
) -> dict[str, Any]:
    """Одна строка significance с флагами значимости."""
    try:
        res = wilcoxon(delta, alternative="two-sided", zero_method="wilcox")
        p = float(res.pvalue)
    except ValueError:
        p = float("nan")
    boot = bootstrap_mean_delta(delta, seed=seed)
    raw_sig = bool(
        not np.isnan(p)
        and p < alpha
        and _ci_excludes_zero(boot["ci_low"], boot["ci_high"])
    )
    row: dict[str, Any] = {
        "level": level,
        "comparison": comp_name,
        "metric": metric,
        "delta": boot["delta"],
        "ci_low": boot["ci_low"],
        "ci_high": boot["ci_high"],
        "p_value": p,
        "test": "wilcoxon",
        "n": len(delta),
        "role": role,
        "p_holm": holm_p,
        "significant_raw_005": raw_sig,
    }
    if role == "primary" and holm_p is not None:
        row["significant_005"] = bool(
            holm_p < alpha
            and _ci_excludes_zero(boot["ci_low"], boot["ci_high"])
        )
    else:
        row["significant_005"] = np.nan
    return row


def panel_paired_tests(
    df_panel: pd.DataFrame,
    metric: str = "auc_pr",
    comparisons: list[tuple[str, str, str | None]] | None = None,
    bb_method: str | None = None,
    alpha: float = 0.05,
    seed: int = 42,
    role: str = "primary",
    apply_holm: bool = True,
) -> list[dict[str, Any]]:
    """Парные тесты по панели рядов."""
    if comparisons is None:
        comparisons = [
            ("FT_vs_ZS", "MOMENT_large_head_ft", "MOMENT_large_zero_shot"),
            ("FT_vs_BB", "MOMENT_large_head_ft", None),
        ]
    if bb_method is None and "is_bb" in df_panel.columns:
        bb_rows = df_panel.loc[df_panel["is_bb"] == 1, "method"]
        if len(bb_rows):
            bb_method = str(bb_rows.iloc[0])
    primary_rows = []
    raw_p = []
    for comp_name, method_hi, method_lo in comparisons:
        pivot = df_panel.pivot(
            index="series_id", columns="method", values=metric
        )
        if method_lo is None:
            method_lo = bb_method or "B1_moving_average"
        delta = pivot[method_hi].values - pivot[method_lo].values
        try:
            res = wilcoxon(
                delta, alternative="two-sided", zero_method="wilcox"
            )
            p = float(res.pvalue)
        except ValueError:
            p = float("nan")
        raw_p.append(p)
        boot = bootstrap_mean_delta(delta, seed=seed)
        primary_rows.append((comp_name, delta, p, boot))
    if apply_holm and role == "primary":
        holm_p = holm_correction(
            [p if not np.isnan(p) else 1.0 for p in raw_p], alpha
        )
    else:
        holm_p = [None] * len(primary_rows)
    rows = []
    for (comp_name, delta, p, boot), ph in zip(primary_rows, holm_p):
        rows.append(
            _paired_row(
                "panel_8",
                comp_name,
                metric,
                delta,
                role,
                alpha,
                seed,
                holm_p=ph,
            )
        )
    return rows


def panel_per_series_deltas(
    df_panel: pd.DataFrame, bb_method: str, metric: str = "auc_pr"
) -> pd.DataFrame:
    """Дельты метрики по каждому ряду панели для primary-сравнений."""
    rows = []
    for comp, hi, lo in (
        ("FT_vs_ZS", "MOMENT_large_head_ft", "MOMENT_large_zero_shot"),
        ("FT_vs_BB", "MOMENT_large_head_ft", bb_method),
    ):
        pivot = df_panel.pivot(
            index="series_id", columns="method", values=metric
        )
        for sid in pivot.index:
            rows.append(
                {
                    "series_id": int(sid),
                    "comparison": comp,
                    "metric": metric,
                    "delta": float(pivot.loc[sid, hi] - pivot.loc[sid, lo]),
                    "role": "auxiliary",
                }
            )
    return pd.DataFrame(rows)


def panel_leave_one_out(
    df_panel: pd.DataFrame,
    bb_method: str,
    metric: str = "auc_pr",
    alpha: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """Leave-one-series-out для primary-сравнений (auxiliary)."""
    rows = []
    series_ids = sorted(df_panel["series_id"].unique())
    for leave in series_ids:
        sub = df_panel[df_panel["series_id"] != leave]
        for comp, hi, lo in (
            ("FT_vs_ZS", "MOMENT_large_head_ft", "MOMENT_large_zero_shot"),
            ("FT_vs_BB", "MOMENT_large_head_ft", bb_method),
        ):
            pivot = sub.pivot(
                index="series_id", columns="method", values=metric
            )
            delta = pivot[hi].values - pivot[lo].values
            row = _paired_row(
                "panel_8_loo",
                comp,
                metric,
                delta,
                "auxiliary",
                alpha,
                seed + int(leave),
                holm_p=None,
            )
            row["left_out_series_id"] = int(leave)
            rows.append(row)
    return pd.DataFrame(rows)


def panel_loo_median_deltas(loo_df: pd.DataFrame) -> pd.DataFrame:
    """Медиана дельт по рядам (из per_series_deltas)."""
    rows = []
    for comp in loo_df["comparison"].unique():
        sub = loo_df[loo_df["comparison"] == comp]
        rows.append(
            {
                "comparison": comp,
                "metric": sub["metric"].iloc[0],
                "median_delta": float(sub["delta"].median()),
                "role": "auxiliary",
            }
        )
    return pd.DataFrame(rows)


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
