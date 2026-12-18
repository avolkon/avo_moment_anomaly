# @title §7: VUS, перекрывающиеся окна и даунсэмплинг ×10
def _s7_group_vus(base_by_method, extended, test_y, ) -> None:
    """Метрики VUS-ROC и VUS-PR на test score."""
    # Интегральные VUS-метрики по непрерывному score на test.
    for method_tag, dat in base_by_method.items():
        test_se = dat["test_se"]
        v_roc = vus_roc(test_y, test_se)
        v_pr = vus_pr(test_y, test_se)
        # Строка extended с VUS и adj_best_f1 основного протокола.
        extended["vus"].append(
            {
                "variant": "vus_range_auc",
                "method": method_tag,
                "role": "auxiliary",
                "vus_roc": v_roc,
                "vus_pr": v_pr,
                "vus_backend": vus_backend_name(),
                "adj_best_f1": dat["base_m"]["adj_best_f1"],
            }
        )

def _s7_group_overlap_stride128(base_by_method, extended, values, labels, val_sl, test_sl, test_y, overlap_stride, device, batch_size, evaluate_fn, ) -> None:
    """Перекрывающиеся окна со stride=128 и медианная реконструкция."""
    # Мелкий stride: медиана реконструкций на val и test.
    for method_tag, dat in base_by_method.items():
        model = dat["model"]
        # Пересчёт score на val/test с мелким stride и порог val-max
        test_ov = overlap_median_recon_scores(
            model,
            values,
            labels,
            test_sl,
            overlap_stride,
            device,
            batch_size,
        )
        val_ov = overlap_median_recon_scores(
            model,
            values,
            labels,
            val_sl,
            overlap_stride,
            device,
            batch_size,
        )
        assert_scores_match_labels(test_ov, test_y)
        tau_ov = threshold_from_val(val_ov, "max")
        # Tau с overlap-val, метрики на overlap-test той же длины.
        m_ov = evaluate_fn(test_y, test_ov, tau_ov)
        extended["overlap_stride128"].append(
            _aux_row(
                "overlap_median_recon",
                method_tag,
                m_ov,
                tau_ov,
                {"stride": overlap_stride},
            )
        )

def _s7_group_downsample_x10(extended, values, labels, splits, test_y, model_zs, ds_factor, device, batch_size, evaluate_fn, ) -> None:
    """Даунсэмпл ×10, ZS SE и апсэмпл score на исходную длину test."""
    # Ряд ×10 короче: пересчёт сплитов и zero-shot SE на test.
    v_ds, lab_ds = downsample_block(values, labels, ds_factor)
    # Срезы fit/val/test в координатах даунсэмплированного ряда
    fit_stop = splits["fit"].stop // ds_factor
    val_stop = splits["val"].stop // ds_factor
    test_start = splits["test"].start // ds_factor
    splits_ds = {
        "fit": slice(0, fit_stop),
        "val": slice(fit_stop, val_stop),
        "test": slice(test_start, len(v_ds)),
    }
    zs_ds = WindowDataset(v_ds, lab_ds, splits_ds["test"], STRIDE_EVAL)
    recon_ds = reconstruct_part(
        model_zs, zs_ds, batch_size=batch_size, device=device
    )
    se_ds = score_from_recon(v_ds[splits_ds["test"]], recon_ds, "se")
    # Порог val-max на даунсэмплированном val.
    tau_ds = threshold_from_val(
        score_from_recon(
            v_ds[splits_ds["val"]],
            reconstruct_part(
                model_zs,
                WindowDataset(v_ds, lab_ds, splits_ds["val"], STRIDE_EVAL),
                batch_size=batch_size,
                device=device,
            ),
            "se",
        ),
        "max",
    )
    # Апсэмпл score на исходную длину test и оценка метрик.
    se_up = upsample_repeat(se_ds, ds_factor, len(test_y))
    assert_scores_match_labels(se_up, test_y)
    m_ds = evaluate_fn(test_y, se_up, tau_ds)
    extended["downsample_x10"].append(
        _aux_row(
            "downsample_x10_zs_paper",
            "MOMENT_large_zero_shot",
            m_ds,
            tau_ds,
            {"factor": ds_factor},
        )
    )



if not dry_run:
    safe_group('vus', lambda: _s7_group_vus(s7_base, s7_extended, test_y))
    safe_group('overlap_stride128', lambda: _s7_group_overlap_stride128(s7_base, s7_extended, ctx_198['values'], ctx_198['labels'], s7_ctx['val_sl'], s7_ctx['test_sl'], test_y, s7_ctx['overlap_stride'], device, batch_inf, eval_fn_198))
    safe_group('downsample_x10', lambda: _s7_group_downsample_x10(s7_extended, ctx_198['values'], ctx_198['labels'], ctx_198['splits'], test_y, model_zs, s7_ctx['ds_factor'], device, batch_inf, eval_fn_198))
for g in ('vus', 'overlap_stride128', 'downsample_x10'):
    df_g = NOTEBOOK_ARTIFACTS.get(f'extended_{g}')
    if df_g is not None and len(df_g):
        show_df(df_g, f'Auxiliary: {g}')
