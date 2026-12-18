# @title §6: статистика панели (продолжение 2)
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


