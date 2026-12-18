# @title run: этапы §5–§8
def nb_stage5_moment_ft() -> None:
    """§5: linear probing и метрики FT на 198."""
    r = NB_RUN
    assert r and r.ctx and r.cache
    values = r.ctx["values"]
    labels = r.ctx["labels"]
    splits = r.ctx["splits"]
    series = r.ctx["series"]
    t0 = time.perf_counter()
    set_context("moment_ft_main", 198)
    with timed("moment_reset_for_finetune"):
        r.model_ft = r.cache.reset_for_finetune()
    ft_res = finetune_head(
        r.model_ft,
        _ds(values, labels, splits["fit"], STRIDE_FIT, r.dry_run, True),
        _ds(values, labels, splits["val"], STRIDE_EVAL, r.dry_run),
        values,
        splits["val"],
        FTConfig(
            max_epochs=r.max_epochs_main, batch_size=r.batch_ft, patience=3
        ),
        device=r.device,
    )
    if r.dry_run or ft_res.history is None:
        _put_frame(
            "ft_history",
            pd.DataFrame(
                [
                    {"epoch": 1, "train_loss": 0.0, "val_mse": 0.0},
                ]
            ),
        )
    else:
        _put_frame("ft_history", pd.DataFrame(ft_res.history))
    m_ft = _moment_metrics(
        r.model_ft,
        values,
        labels,
        splits,
        series.anomaly,
        r.batch_inf,
        r.device,
        r.dry_run,
        "MOMENT_large_head_ft",
    )
    rows = list(r.metrics_main_rows)
    rows.append(m_ft)
    r.metrics_main_rows = rows
    _put_frame("metrics_main", pd.DataFrame(r.metrics_main_rows))
    r.timing_rows.append(
        {"stage": "moment_ft_main", "seconds": time.perf_counter() - t0}
    )
    _nb_save_test_scores_198()


def _nb_save_test_scores_198() -> None:
    """Сохраняет SE на test 198 для графиков ZS/FT в ноутбуке."""
    r = NB_RUN
    assert r and r.ctx and r.model_zs and r.model_ft and r.bb
    values = r.ctx["values"]
    labels = r.ctx["labels"]
    splits = r.ctx["splits"]
    series = r.ctx["series"]
    test_sl = splits["test"]
    if r.dry_run:
        n_test = test_sl.stop - (test_sl.start or 0)
        rng = np.random.default_rng(42)
        _put_dict(
            "moment_test_scores_198",
            {
                "zs_se": rng.random(n_test).astype(np.float32),
                "ft_se": rng.random(n_test).astype(np.float32),
                "tau_zs": 0.5,
                "tau_ft": 0.5,
                "test_start": int(test_sl.start or 0),
            },
        )
        return
    tds = WindowDataset(values, labels, test_sl, STRIDE_EVAL)
    test_recon_zs = reconstruct_part(r.model_zs, tds, r.batch_inf, r.device)
    test_recon_ft = reconstruct_part(r.model_ft, tds, r.batch_inf, r.device)
    bb_scores = compute_baseline_scores(r.bb, values, splits["fit"])[test_sl]
    zs_scores = score_from_recon(values[test_sl], test_recon_zs, "se")
    ft_scores = score_from_recon(values[test_sl], test_recon_ft, "se")
    val_sl = splits["val"]
    val_ds = WindowDataset(values, labels, val_sl, STRIDE_EVAL)
    val_recon_zs = reconstruct_part(r.model_zs, val_ds, r.batch_inf, r.device)
    val_recon_ft = reconstruct_part(r.model_ft, val_ds, r.batch_inf, r.device)
    tau_zs = threshold_from_val(
        score_from_recon(values[val_sl], val_recon_zs, "se"), "max"
    )
    tau_ft = threshold_from_val(
        score_from_recon(values[val_sl], val_recon_ft, "se"), "max"
    )
    _put_dict(
        "moment_test_scores_198",
        {
            "zs_se": zs_scores.astype(np.float32),
            "ft_se": ft_scores.astype(np.float32),
            "tau_zs": float(tau_zs),
            "tau_ft": float(tau_ft),
            "test_start": int(test_sl.start or 0),
        },
    )
    r.sig_rows.extend(
        series_198_auxiliary_rows(
            values,
            labels,
            splits,
            zs_scores,
            ft_scores,
            bb_scores,
            test_recon_zs,
            test_recon_ft,
            tds,
        )
    )


def nb_stage6_panel() -> None:
    """§6: панель BB/ZS/FT и significance."""
    r = NB_RUN
    assert r and r.cache and r.bb
    panel_rows: list[dict] = []
    for uid in r.panel_ids:
        t_series = time.perf_counter()
        set_context(f"panel_{uid}", uid)
        p = prepare_series_context(uid, main_series=False)
        pv, plab, pspl, pan = (
            p["values"],
            p["labels"],
            p["splits"],
            p["series"].anomaly,
        )
        m_bb = evaluate_baseline_on_test(r.bb, pv, plab, pspl, pan, "max")
        m_bb.update(series_id=uid, method=r.bb, is_bb=1)
        panel_rows.append(m_bb)
        pzs = r.cache.reset_zero_shot()
        mpzs = _moment_metrics(
            pzs,
            pv,
            plab,
            pspl,
            pan,
            r.batch_inf,
            r.device,
            r.dry_run,
            "MOMENT_large_zero_shot",
        )
        mpzs["series_id"] = uid
        panel_rows.append(mpzs)
        pft = r.cache.reset_for_finetune()
        finetune_head(
            pft,
            _ds(pv, plab, pspl["fit"], STRIDE_FIT, r.dry_run, True),
            _ds(pv, plab, pspl["val"], STRIDE_EVAL, r.dry_run),
            pv,
            pspl["val"],
            FTConfig(max_epochs=r.max_epochs_panel, batch_size=r.batch_ft),
            checkpoint_name=f"moment_head_panel_{uid}.pt",
            device=r.device,
        )
        mpft = _moment_metrics(
            pft,
            pv,
            plab,
            pspl,
            pan,
            r.batch_inf,
            r.device,
            r.dry_run,
            "MOMENT_large_head_ft",
        )
        mpft["series_id"] = uid
        panel_rows.append(mpft)
        r.timing_rows.append(
            {
                "stage": f"panel_{uid}",
                "seconds": time.perf_counter() - t_series,
            }
        )
    r.panel_rows = panel_rows
    df_panel = pd.DataFrame(panel_rows)
    _put_frame("metrics_panel", df_panel)
    sig_rows = panel_paired_tests(df_panel, metric="auc_pr", bb_method=r.bb)
    for aux_metric in ("auc_roc", "adj_best_f1"):
        sig_rows.extend(
            panel_paired_tests(
                df_panel,
                metric=aux_metric,
                bb_method=r.bb,
                role="auxiliary",
                apply_holm=False,
            )
        )
    per_series = panel_per_series_deltas(df_panel, r.bb, metric="auc_pr")
    _put_frame("per_series_deltas", per_series)
    loo_df = panel_leave_one_out(df_panel, r.bb, metric="auc_pr")
    median_rows = []
    for comp in per_series["comparison"].unique():
        sub = per_series[per_series["comparison"] == comp]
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
    _put_frame(
        "sensitivity_loo",
        pd.concat([loo_df, pd.DataFrame(median_rows)], ignore_index=True),
    )
    r.sig_rows = list(sig_rows)
    _put_frame("significance", pd.DataFrame(r.sig_rows))


def nb_stage7_extended() -> None:
    """§7: сетка score×порог и auxiliary."""
    r = NB_RUN
    assert r and r.ctx and r.cache
    values = r.ctx["values"]
    labels = r.ctx["labels"]
    splits = r.ctx["splits"]
    series = r.ctx["series"]

    def eval_fn(y, s, tau, adj_best_f1_value=None):
        """Обёртка evaluate_scores с границами аномалии 198."""
        return evaluate_scores(
            y,
            s,
            tau,
            anomaly_global=series.anomaly,
            test_start=splits["test"].start,
            adj_best_f1_value=adj_best_f1_value,
        )

    t0 = time.perf_counter()
    set_context("extended_section7", 198)
    if r.dry_run:
        ext_rows = [
            {
                "method": "dry_run",
                "score_kind": "se",
                "threshold_rule": "max",
                "selection_role": "primary_val_selected",
            }
        ]
        selected_rows = []
    else:
        ext_rows, selected_rows = run_extended_section7(
            values,
            labels,
            splits,
            series.anomaly,
            r.cache.reset_zero_shot(),
            r.model_ft,
            r.device,
            r.batch_inf,
            int(r.config["seed"]),
            eval_fn,
        )
    _put_frame("extended_score_threshold", pd.DataFrame(ext_rows))
    if selected_rows:
        _put_frame("extended_selected", pd.DataFrame(selected_rows))
    t1 = time.perf_counter()
    aux_res = run_section7_auxiliary(
        values,
        labels,
        splits,
        series.anomaly,
        r.model_zs if not r.dry_run else None,
        r.model_ft if not r.dry_run else None,
        r.device,
        r.batch_inf,
        r.config,
        r.panel_ids,
        eval_fn,
        dry_run=r.dry_run,
    )
    _put_frame("working_point", aux_res["working"])
    if isinstance(aux_res.get("extended"), pd.DataFrame):
        _put_frame("extended_auxiliary", aux_res["extended"])
    elif aux_res.get("extended") is not None:
        NOTEBOOK_ARTIFACTS["extended_groups"] = aux_res["extended"]
    if not r.dry_run and selected_rows:
        enrich_working_point_section7(selected_rows)
    r.timing_rows.append(
        {"stage": "extended_section7", "seconds": time.perf_counter() - t0}
    )
    r.timing_rows.append(
        {"stage": "section7_auxiliary", "seconds": time.perf_counter() - t1}
    )


def nb_stage8_finalize() -> dict:
    """§8: тайминг и config_sha256 (конец)."""
    r = NB_RUN
    assert r
    actual = time.perf_counter() - r.run_start_perf
    _put_frame("full_run_timing", pd.DataFrame(r.timing_rows))
    budget = {
        "actual_seconds": actual,
        "actual_minutes": actual / 60.0,
        "run_start_utc": r.run_start_utc,
        "run_end_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": r.dry_run,
    }
    _put_dict("run_budget_summary", budget)
    manifest = {
        "config_sha256": verify_config_sha256(r.config),
        "actual_seconds": actual,
        "dry_run": r.dry_run,
    }
    _put_dict("run_manifest", manifest)
    return NOTEBOOK_ARTIFACTS
