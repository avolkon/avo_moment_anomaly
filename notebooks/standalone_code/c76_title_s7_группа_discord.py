# @title §7: discord на восьми рядах панели
def _s7_group_discord(extended, values, labels, splits, test_sl, test_y, panel_series_ids, min_lag, max_lag, discord_ds, evaluate_fn, ) -> None:
    """Discord NN на даунсэмпле: ряд 198 и панель."""
    # Эталон discord на ряде 198 в координатах даунсэмпла.
    train_raw = values[splits["fit"]]
    test_raw = values[test_sl]
    tr_ds, _ = downsample_block(
        train_raw, labels[splits["fit"]], discord_ds
    )
    te_ds, _ = downsample_block(test_raw, test_y, discord_ds)
    period_d = estimate_period_acf(
        tr_ds, min_lag, min(max_lag, len(tr_ds) // 4)
    )
    # Discord-score на даунсэмпле и выравнивание на длину test.
    disc = discord_scores(tr_ds, te_ds, period_d)
    disc_full = align_scores_to_length(disc, len(test_y), fill="last")
    assert_scores_match_labels(disc_full, test_y)
    tau_d = threshold_from_val(disc_full, "max")
    m_disc = evaluate_fn(test_y, disc_full, tau_d)
    extended["discord"].append(
        _aux_row(
            "discord_nn",
            "B_discord_reference",
            m_disc,
            tau_d,
            {
                "series_id": 198,
                "period": period_d,
                "downsample": discord_ds,
            },
        )
    )
    # Те же шаги для остальных рядов панели (кроме эталона 198)
    # Панель: discord на каждом ряде кроме уже обработанного 198.
    for uid in panel_series_ids:
        if int(uid) == 198:
            continue
        # Panel split: discord только на test-префиксе каждого uid.
        pctx = prepare_series_context(uid, main_series=False)
        pv, plab, ps = pctx["values"], pctx["labels"], pctx["splits"]
        tr_d, _ = downsample_block(
            pv[ps["fit"]], plab[ps["fit"]], discord_ds
        )
        te_d, _ = downsample_block(
            pv[ps["test"]], plab[ps["test"]], discord_ds
        )
        per = estimate_period_acf(
            tr_d, min_lag, min(max_lag, len(tr_d) // 4)
        )
        dsc = discord_scores(tr_d, te_d, per)
        te_y = plab[ps["test"]]
        sc = align_scores_to_length(dsc, len(te_y), fill="last")
        assert_scores_match_labels(sc, te_y)
        tau_p = threshold_from_val(sc, "max")
        # Метрики discord на test панельного ряда (auxiliary).
        m_p = evaluate_fn(te_y, sc, tau_p)
        extended["discord"].append(
            _aux_row(
                "discord_nn",
                f"panel_{uid}",
                m_p,
                tau_p,
                {
                    "series_id": uid,
                    "period": per,
                    "downsample": discord_ds,
                },
            )
        )



if not dry_run:
    safe_group('discord', lambda: _s7_group_discord(s7_extended, ctx_198['values'], ctx_198['labels'], ctx_198['splits'], s7_ctx['test_sl'], test_y, panel_ids, s7_ctx['min_lag'], s7_ctx['max_lag'], s7_ctx['discord_ds'], eval_fn_198))
df_g = NOTEBOOK_ARTIFACTS.get('extended_discord')
if df_g is not None and len(df_g):
    show_df(df_g, 'Auxiliary: discord')
