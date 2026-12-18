# @title lib: section7_auxiliary — run orchestrator
def run_section7_auxiliary(values, labels, splits, series_anomaly, model_zs, model_ft, device, batch_size, config, panel_series_ids, evaluate_fn, _results_dir_unused=None, dry_run=False):
    """Считает вспомогательные варианты раздела 7 и working_point."""
    import pandas as pd
    seed = int(config.get('seed', 42))
    ctx = _s7_aux_setup(config, values, labels, splits, seed)
    working = []
    extended = {'period_smooth': [], 'mad_norm': [], 'event_prf1': [], 'adj_random': [], 'vus': [], 'downsample_x10': [], 'discord': [], 'overlap_stride128': []}
    errors = []
    failed_groups = []
    if dry_run:
        finalize_auxiliary_outputs(working, extended, _results_dir_unused)
        return {'working': pd.DataFrame(working), 'extended': pd.DataFrame(), 'failed_groups': failed_groups, 'errors': errors}
    val_sl, test_sl = (ctx['val_sl'], ctx['test_sl'])
    test_y = ctx['test_y']
    val_ds = WindowDataset(values, labels, val_sl, STRIDE_EVAL)
    test_ds = WindowDataset(values, labels, test_sl, STRIDE_EVAL)

    def safe_group(group, fn):
        try:
            fn()
            _write_group_csv(_results_dir_unused, group, extended[group])
        except Exception as exc:
            failed_groups.append(group)
            _log_aux_error(_results_dir_unused, errors, group, exc)
            print(f'section7_auxiliary FAILED group={group}: {exc}')
    base_by_method = _s7_reference_baselines(model_zs, model_ft, values, labels, val_sl, test_sl, test_y, val_ds, test_ds, batch_size, device, evaluate_fn, working)
    safe_group('period_smooth', lambda: _s7_group_period_smooth(base_by_method, extended, ctx['period'], test_y, evaluate_fn))
    safe_group('mad_norm', lambda: _s7_group_mad_norm(base_by_method, extended, values, labels, val_sl, test_y, ctx['values_syn'], ctx['val_y_syn'], ctx['mad_w'], ctx['k_grid'], device, batch_size, evaluate_fn))
    safe_group('event_prf1', lambda: _s7_group_event_prf1(base_by_method, extended, test_y, evaluate_fn))
    safe_group('adj_random', lambda: _s7_group_adj_random(base_by_method, extended, test_y, ctx['n_rand'], seed))
    safe_group('vus', lambda: _s7_group_vus(base_by_method, extended, test_y))
    safe_group('overlap_stride128', lambda: _s7_group_overlap_stride128(base_by_method, extended, values, labels, val_sl, test_sl, test_y, ctx['overlap_stride'], device, batch_size, evaluate_fn))
    safe_group('downsample_x10', lambda: _s7_group_downsample_x10(extended, values, labels, splits, test_y, model_zs, ctx['ds_factor'], device, batch_size, evaluate_fn))
    safe_group('discord', lambda: _s7_group_discord(extended, values, labels, splits, test_sl, test_y, panel_series_ids, ctx['min_lag'], ctx['max_lag'], ctx['discord_ds'], evaluate_fn))
    ext_df = finalize_auxiliary_outputs(working, extended, _results_dir_unused)
    if failed_groups:
        print('section7_auxiliary FAILED groups:', ', '.join(failed_groups))
    return {'working': pd.DataFrame(working), 'extended': ext_df, 'failed_groups': failed_groups, 'errors': errors}

def enrich_working_point_section7(
    _results_dir_unused,
    selected_rows: list[dict],
) -> None:
    """Добавляет выбранную рабочую точку раздела 7 и подписи к baseline SE."""
    import pandas as pd

    path = Path(_results_dir_unused) / "working_point.csv"
    if not path.exists():
        return
    # Подписи metric_role и строки выбранной рабочей точки раздела 7
    wp = pd.read_csv(path)
    if "metric_role" not in wp.columns:
        wp["metric_role"] = "auxiliary"
    # Подписи baseline SE и top1 для читаемости working_point.
    wp.loc[wp["variant"] == "reference_baseline_se_valmax", "metric_role"] = (
        "baseline_se_valmax_main_protocol"
    )
    wp.loc[wp["variant"] == "top1_argmax_pm100", "metric_role"] = (
        "auxiliary_top1_ucr"
    )
    # Строки первичного выбора раздела 7 из extended_selected.
    extras = []
    for row in selected_rows:
        # Перенос победителя сетки score×порог в человекочитаемый CSV.
        extras.append(
            {
                "variant": "section7_selected_working_point",
                "method": row.get("method"),
                "role": "working_point_section7",
                "metric_role": "primary_section7_selection",
                "score_kind": row.get("score_kind"),
                "threshold_rule": row.get("threshold_rule"),
                "tau": row.get("tau"),
                "adj_best_f1": row.get("adj_best_f1"),
                "auc_pr": row.get("auc_pr"),
                "auc_roc": row.get("auc_roc"),
                "precision": row.get("precision"),
                "recall": row.get("recall"),
                "f1": row.get("f1"),
                "ucr_hit": row.get("ucr_hit"),
                "selection_ref": "extended_selected.csv",
            }
        )
    if extras:
        wp = pd.concat([wp, pd.DataFrame(extras)], ignore_index=True)

def finalize_auxiliary_outputs(
    working: list[dict],
    extended: dict[str, list[dict]],
    _results_dir_unused,
) -> "pd.DataFrame":
    """Сводный extended_auxiliary.csv и обновление working_point."""
    from pathlib import Path

    import pandas as pd

    _results_dir_unused=None)
    _results_dir_unused.mkdir(parents=True, exist_ok=True)
        _results_dir_unused / "working_point.csv", index=False
    )
    # Развёртка словаря групп в плоский extended_auxiliary.
    ext_rows: List[dict] = []
    for key, rows in extended.items():
        for r in rows:
            row = dict(r)
            row["aux_group"] = key
            ext_rows.append(row)
    ext = pd.DataFrame(ext_rows)
    # Один файл для сверки всех auxiliary-групп вне primary pipeline.
    return ext
