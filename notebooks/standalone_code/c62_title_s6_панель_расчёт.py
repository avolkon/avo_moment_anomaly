# @title §6: метрики BB, ZS и FT на восьми рядах панели
for uid in panel_ids:
    t_series = time.perf_counter()
    set_context(f"panel_{uid}", uid)
    p = prepare_series_context(uid, main_series=False)
    pv, plab, pspl, pan = (
        p["values"],
        p["labels"],
        p["splits"],
        p["series"].anomaly,
    )
    m_bb = evaluate_baseline_on_test(bb_method, pv, plab, pspl, pan, "max")
    m_bb.update(series_id=uid, method=bb_method, is_bb=1)
    panel_rows.append(m_bb)
    pzs = model_cache.reset_zero_shot()
    mpzs = _moment_metrics(
        pzs,
        pv,
        plab,
        pspl,
        pan,
        batch_inf,
        device,
        dry_run,
        "MOMENT_large_zero_shot",
    )
    mpzs["series_id"] = uid
    panel_rows.append(mpzs)
    pft = model_cache.reset_for_finetune()
    finetune_head(
        pft,
        _ds(pv, plab, pspl["fit"], STRIDE_FIT, dry_run, True),
        _ds(pv, plab, pspl["val"], STRIDE_EVAL, dry_run),
        pv,
        pspl["val"],
        FTConfig(max_epochs=max_epochs_panel, batch_size=batch_ft),
        checkpoint_name=f"moment_head_panel_{uid}.pt",
        device=device,
    )
    mpft = _moment_metrics(
        pft,
        pv,
        plab,
        pspl,
        pan,
        batch_inf,
        device,
        dry_run,
        "MOMENT_large_head_ft",
    )
    mpft["series_id"] = uid
    panel_rows.append(mpft)
    timing_rows.append(
        {"stage": f"panel_{uid}", "seconds": time.perf_counter() - t_series}
    )
df_panel = pd.DataFrame(panel_rows)
NOTEBOOK_ARTIFACTS["metrics_panel"] = df_panel
panel_sig_rows = panel_paired_tests(
    df_panel,
    metric="auc_pr",
    bb_method=bb_method,
)
sig_rows.extend(panel_sig_rows)
for aux_metric in ("auc_roc", "adj_best_f1"):
    sig_rows.extend(
        panel_paired_tests(
            df_panel,
            metric=aux_metric,
            bb_method=bb_method,
            role="auxiliary",
            apply_holm=False,
        )
    )
NOTEBOOK_ARTIFACTS["per_series_deltas"] = panel_per_series_deltas(
    df_panel, bb_method, metric="auc_pr"
)
loo_df = panel_leave_one_out(df_panel, bb_method, metric="auc_pr")
median_rows = []
for comp in NOTEBOOK_ARTIFACTS["per_series_deltas"]["comparison"].unique():
    sub = NOTEBOOK_ARTIFACTS["per_series_deltas"][
        NOTEBOOK_ARTIFACTS["per_series_deltas"]["comparison"] == comp
    ]
    median_rows.append(
        {
            "left_out_series_id": -1,
            "comparison": comp,
            "metric": "auc_pr",
            "delta": float(sub["delta"].median()),
            "ci_low": np.nan,
            "ci_high": np.nan,
            "p_value": np.nan,
            "test": "median_per_series",
            "n": len(sub),
            "role": "auxiliary",
            "level": "panel_8_loo",
        }
    )
NOTEBOOK_ARTIFACTS["sensitivity_loo"] = pd.concat(
    [loo_df, pd.DataFrame(median_rows)], ignore_index=True
)
NOTEBOOK_ARTIFACTS["significance"] = pd.DataFrame(sig_rows)
