# @title §7: подготовка val и эталонные скоры SE
def _s7_aux_setup(config, values, labels, splits, seed):
    """Параметры auxiliary и синтетический val."""
    aux_cfg = config.get("section7_auxiliary", {})
    min_lag = int(aux_cfg.get("acf_min_lag", 10))
    max_lag = int(aux_cfg.get("acf_max_lag", 5000))
    mad_w = int(aux_cfg.get("mad_window", 10 * 512))
    k_grid = list(aux_cfg.get("mad_k_grid", [3, 5, 7, 9]))
    n_rand = int(aux_cfg.get("random_adj_n_seeds", 20))
    ds_factor = int(aux_cfg.get("downsample_factor", 10))
    discord_ds = int(aux_cfg.get("discord_downsample", 10))
    overlap_stride = int(aux_cfg.get("overlap_stride", 128))
    val_sl, test_sl = (splits["val"], splits["test"])
    test_y = labels[test_sl]
    values_syn, val_y_syn = values_with_synthetic_val(
        values,
        val_sl,
        seed=seed,
    )
    period = estimate_period_acf(
        values[splits["fit"]],
        min_lag,
        max_lag,
    )
    return {
        "min_lag": min_lag,
        "max_lag": max_lag,
        "mad_w": mad_w,
        "k_grid": k_grid,
        "n_rand": n_rand,
        "ds_factor": ds_factor,
        "discord_ds": discord_ds,
        "overlap_stride": overlap_stride,
        "val_sl": val_sl,
        "test_sl": test_sl,
        "test_y": test_y,
        "values_syn": values_syn,
        "val_y_syn": val_y_syn,
        "period": period,
    }


def _s7_reference_baselines(
    model_zs,
    model_ft_198,
    values,
    labels,
    val_sl,
    test_sl,
    test_y,
    val_ds,
    test_ds,
    batch_size,
    device,
    evaluate_fn,
    working,
):
    """Базовый SE val-max для ZS и FT (веса ряда 198)."""
    base_by_method = {}
    for method_tag, model in (
        ("MOMENT_large_zero_shot", model_zs),
        ("MOMENT_large_head_ft", model_ft_198),
    ):
        val_recon = reconstruct_part(
            model,
            val_ds,
            batch_size=batch_size,
            device=device,
        )
        test_recon = reconstruct_part(
            model,
            test_ds,
            batch_size=batch_size,
            device=device,
        )
        val_se = score_from_recon(values[val_sl], val_recon, "se")
        test_se = score_from_recon(values[test_sl], test_recon, "se")
        tau = threshold_from_val(val_se, "max")
        assert_scores_match_labels(test_se, test_y)
        base_m = evaluate_fn(test_y, test_se, tau)
        base_by_method[method_tag] = {
            "model": model,
            "val_se": val_se,
            "test_se": test_se,
            "tau": tau,
            "base_m": base_m,
        }
        row_ref = _aux_row(
            "reference_baseline_se_valmax",
            method_tag,
            base_m,
            tau,
        )
        row_ref["metric_role"] = "baseline_se_valmax_main_protocol"
        working.append(row_ref)
        working.append(
            _aux_row(
                "top1_argmax_pm100",
                method_tag,
                {
                    "ucr_hit": base_m.get("ucr_hit", 0),
                    "adj_best_f1": base_m["adj_best_f1"],
                    "auc_pr": base_m["auc_pr"],
                },
                tau,
            )
        )
    return base_by_method


s7_working: list = []
s7_extended = {
    "period_smooth": [],
    "mad_norm": [],
    "event_prf1": [],
    "adj_random": [],
    "vus": [],
    "downsample_x10": [],
    "discord": [],
    "overlap_stride128": [],
}
s7_errors: list = []

s7_ctx = _s7_aux_setup(
    CONFIG,
    ctx_198["values"],
    ctx_198["labels"],
    ctx_198["splits"],
    int(CONFIG["seed"]),
)
val_sl, test_sl = s7_ctx["val_sl"], s7_ctx["test_sl"]
test_y = s7_ctx["test_y"]
val_ds = WindowDataset(
    ctx_198["values"],
    ctx_198["labels"],
    val_sl,
    STRIDE_EVAL,
)
test_ds = WindowDataset(
    ctx_198["values"],
    ctx_198["labels"],
    test_sl,
    STRIDE_EVAL,
)
