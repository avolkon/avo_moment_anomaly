# @title §6: бутстрэп по окнам и вспомогательные проверки ряда 198
def series_198_auxiliary_rows(
    values: np.ndarray,
    labels: np.ndarray,
    splits: dict,
    test_scores_zs: np.ndarray,
    test_scores_ft: np.ndarray,
    test_scores_bb: np.ndarray,
    test_recon_zs: np.ndarray,
    test_recon_ft: np.ndarray,
    test_ds: WindowDataset,
    alpha: float = 0.05,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Вспомогательный анализ ряда 198 (техдизайн 7.2)."""
    test_sl = splits["test"]
    test_y = labels[test_sl]
    owners = test_window_owner_indices(test_ds, len(test_y))
    rows = []

    def ap(y, s):
        """Average precision; nan при одном классе в y."""
        if len(np.unique(y)) < 2:
            return float("nan")
        return float(average_precision_score(y, s))

    def roc(y, s):
        """ROC-AUC; nan при одном классе в y."""
        if len(np.unique(y)) < 2:
            return float("nan")
        return float(roc_auc_score(y, s))

    for comp, sa, sb in (
        ("FT_vs_ZS", test_scores_ft, test_scores_zs),
        ("FT_vs_BB", test_scores_ft, test_scores_bb),
    ):
        for metric_name, fn in (("auc_pr", ap), ("auc_roc", roc)):
            boot = paired_window_bootstrap(
                test_y, sa, sb, owners, fn, seed=seed
            )
            p_report = (
                boot["p_value_bound"]
                if boot["p_boot"] == 0.0
                else boot["p_boot"]
            )
            rows.append(
                {
                    "level": "series_198",
                    "comparison": comp,
                    "metric": metric_name,
                    "delta": boot["delta"],
                    "ci_low": boot["ci_low"],
                    "ci_high": boot["ci_high"],
                    "p_value": boot["p_boot"],
                    "p_value_bound": boot["p_value_bound"],
                    "p_value_note": boot["p_value_note"],
                    "test": "bootstrap_windows",
                    "n": int(len(np.unique(owners))),
                    "role": "auxiliary",
                    "p_holm": np.nan,
                    "significant_005": np.nan,
                    "significant_raw_005": bool(
                        p_report < alpha
                        and _ci_excludes_zero(boot["ci_low"], boot["ci_high"])
                    ),
                }
            )
    test_x = values[test_sl]
    mse_zs = []
    mse_ft = []
    for start in test_ds.starts:
        s0 = int(start)
        s1 = min(s0 + test_ds.seq_len, len(test_y))
        lab = test_y[s0:s1]
        if np.any(lab > 0):
            continue
        seg = slice(s0, s1)
        mse_zs.append(float(np.mean((test_x[seg] - test_recon_zs[seg]) ** 2)))
        mse_ft.append(float(np.mean((test_x[seg] - test_recon_ft[seg]) ** 2)))
    if len(mse_zs) > 1:
        d_mse = np.array(mse_ft) - np.array(mse_zs)
        try:
            p_mse = float(wilcoxon(d_mse, alternative="two-sided").pvalue)
        except ValueError:
            p_mse = float("nan")
        boot_m = bootstrap_mean_delta(d_mse, seed=seed)
        rows.append(
            {
                "level": "series_198",
                "comparison": "FT_vs_ZS_recon_mse_normal_windows",
                "metric": "mse",
                "delta": boot_m["delta"],
                "ci_low": boot_m["ci_low"],
                "ci_high": boot_m["ci_high"],
                "p_value": p_mse,
                "test": "wilcoxon",
                "n": len(d_mse),
                "role": "auxiliary",
                "p_holm": np.nan,
                "significant_005": np.nan,
                "significant_raw_005": bool(
                    not np.isnan(p_mse)
                    and p_mse < alpha
                    and _ci_excludes_zero(boot_m["ci_low"], boot_m["ci_high"])
                ),
            }
        )
    return rows


def score_variants_for_part(
    model,
    values: np.ndarray,
    labels: np.ndarray,
    part_slice: slice,
    device: str,
    batch_size: int,
    with_interleaved: bool,
) -> Dict[str, np.ndarray]:
    """Реконструкция части и виды score (interleaved при необходимости)."""
    ds = WindowDataset(values, labels, part_slice, STRIDE_EVAL)
    recon = reconstruct_part(model, ds, batch_size=batch_size, device=device)
    x = values[part_slice]
    inter = None
    if with_interleaved:
        inter = interleaved_scores_part(
            model, ds, batch_size=batch_size, device=device
        )
    return build_score_variants(x, recon, interleaved_scores=inter)


if NOTEBOOK_ARTIFACTS.pop("_bootstrap_sig_pending", False):
    pack = NOTEBOOK_ARTIFACTS["moment_test_scores_198"]
    values, labels, splits = (
        ctx_198["values"], ctx_198["labels"], ctx_198["splits"],
    )
    test_sl = splits["test"]
    tds = WindowDataset(values, labels, test_sl, STRIDE_EVAL)
    test_recon_zs = reconstruct_part(
        model_zs, tds, batch_size=batch_inf, device=device,
    )
    test_recon_ft = reconstruct_part(
        model_ft, tds, batch_size=batch_inf, device=device,
    )
    bb_scores = compute_baseline_scores(
        bb_method, values, splits["fit"],
    )[test_sl]
    sig_rows.extend(
        series_198_auxiliary_rows(
            values,
            labels,
            splits,
            pack["zs_se"],
            pack["ft_se"],
            bb_scores,
            test_recon_zs,
            test_recon_ft,
            tds,
        )
    )



def run_extended_section7(
    values: np.ndarray,
    labels: np.ndarray,
    splits: dict,
    series_anomaly: tuple[int, int],
    model_zs,
    model_ft,
    device: str,
    batch_size: int,
    seed: int,
    evaluate_fn: Callable,
) -> Tuple[List[dict], List[dict]]:
    """Сетка score×порог: val+синтетика, порог и отчёт на val/test."""
    val_sl, test_sl = (splits["val"], splits["test"])
    values_syn, val_y_syn = values_with_synthetic_val(
        values, val_sl, seed=seed
    )
    test_y = labels[test_sl]
    ext_rows: List[dict] = []
    selected_rows: List[dict] = []
    for method_tag, model in (
        ("MOMENT_large_zero_shot", model_zs),
        ("MOMENT_large_head_ft", model_ft),
    ):
        val_syn_map = score_variants_for_part(
            model,
            values_syn,
            labels,
            val_sl,
            device,
            batch_size,
            with_interleaved=True,
        )
        val_clean_map = score_variants_for_part(
            model,
            values,
            labels,
            val_sl,
            device,
            batch_size,
            with_interleaved=True,
        )
        test_map = score_variants_for_part(
            model,
            values,
            labels,
            test_sl,
            device,
            batch_size,
            with_interleaved=True,
        )
        best_kind, best_rule = select_best_score_threshold_val(
            val_y_syn, val_syn_map
        )
        rows = grid_extended_rows(
            method_tag, val_clean_map, test_map, test_y, evaluate_fn
        )
        for row in rows:
            row["selection_role"] = (
                "primary_val_selected"
                if row["score_kind"] == best_kind
                and row["threshold_rule"] == best_rule
                else "auxiliary_test_report"
            )
        ext_rows.extend(rows)
        chosen = [
            r for r in rows if r["selection_role"] == "primary_val_selected"
        ][0]
        chosen["val_selection_f1_kind"] = best_kind
        chosen["val_selection_f1_rule"] = best_rule
        selected_rows.append(chosen)
    return (ext_rows, selected_rows)
