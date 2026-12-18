# @title lib: section7 — run auxiliary orchestrator


def run_section7_auxiliary(
    values,
    labels,
    splits,
    series_anomaly,
    model_zs,
    model_ft,
    device,
    batch_size,
    config,
    panel_series_ids,
    evaluate_fn,
    dry_run=False,
):
    """Считает вспомогательные варианты раздела 7 и working_point."""
    seed = int(config.get("seed", 42))
    ctx = _s7_aux_setup(config, values, labels, splits, seed)
    working: list = []
    extended = {
        "period_smooth": [],
        "mad_norm": [],
        "event_prf1": [],
        "adj_random": [],
        "vus": [],
        "downsample_x10": [],
        "discord": [],
        "overlap_stride128": [],
    }
    errors: list = []
    failed_groups: list = []

    def safe_group(group: str, fn) -> None:
        try:
            fn()
            _write_group_csv(group, extended[group])
        except Exception as exc:
            failed_groups.append(group)
            _log_aux_error(errors, group, exc)
            print(f"section7_auxiliary FAILED group={group}: {exc}")

    if dry_run:
        finalize_auxiliary_outputs(working, extended)
        return {
            "working": pd.DataFrame(working),
            "extended": pd.DataFrame(),
            "failed_groups": failed_groups,
            "errors": errors,
        }
    val_sl, test_sl = ctx["val_sl"], ctx["test_sl"]
    test_y = ctx["test_y"]
    val_ds = WindowDataset(values, labels, val_sl, STRIDE_EVAL)
    test_ds = WindowDataset(values, labels, test_sl, STRIDE_EVAL)
    base = _s7_reference_baselines(
        model_zs,
        model_ft,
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
    )
    safe_group(
        "period_smooth",
        lambda: _s7_group_period_smooth(
            base,
            extended,
            ctx["period"],
            test_y,
            evaluate_fn,
        ),
    )
    safe_group(
        "mad_norm",
        lambda: _s7_group_mad_norm(
            base,
            extended,
            values,
            labels,
            val_sl,
            test_y,
            ctx["values_syn"],
            ctx["val_y_syn"],
            ctx["mad_w"],
            ctx["k_grid"],
            device,
            batch_size,
            evaluate_fn,
        ),
    )
    safe_group(
        "event_prf1",
        lambda: _s7_group_event_prf1(
            base,
            extended,
            test_y,
            evaluate_fn,
        ),
    )
    safe_group(
        "adj_random",
        lambda: _s7_group_adj_random(
            base,
            extended,
            test_y,
            ctx["n_rand"],
            seed,
        ),
    )
    safe_group("vus", lambda: _s7_group_vus(base, extended, test_y))
    safe_group(
        "overlap_stride128",
        lambda: _s7_group_overlap_stride128(
            base,
            extended,
            values,
            labels,
            val_sl,
            test_sl,
            test_y,
            ctx["overlap_stride"],
            device,
            batch_size,
            evaluate_fn,
        ),
    )
    safe_group(
        "downsample_x10",
        lambda: _s7_group_downsample_x10(
            extended,
            values,
            labels,
            splits,
            test_y,
            model_zs,
            ctx["ds_factor"],
            device,
            batch_size,
            evaluate_fn,
        ),
    )
    safe_group(
        "discord",
        lambda: _s7_group_discord(
            extended,
            values,
            labels,
            splits,
            test_sl,
            test_y,
            panel_series_ids,
            ctx["min_lag"],
            ctx["max_lag"],
            ctx["discord_ds"],
            evaluate_fn,
        ),
    )
    ext_df = finalize_auxiliary_outputs(working, extended)
    if failed_groups:
        print("section7_auxiliary FAILED groups:", ", ".join(failed_groups))
    return {
        "working": pd.DataFrame(working),
        "extended": ext_df,
        "failed_groups": failed_groups,
        "errors": errors,
    }
