# @title §7: сглаживание по периоду, MAD и событийные метрики
def _s7_group_period_smooth(base_by_method, extended, period, test_y, evaluate_fn, ) -> None:
    """Сглаживание score окном ACF-периода и новый порог."""
    # Окно сглаживания не меньше оценённого периода ряда.
    sm_w = max(3, period)
    # Порог и метрики на сглаженных val/test score
    for method_tag, dat in base_by_method.items():
        val_se, test_se = dat["val_se"], dat["test_se"]
        test_sm = _rolling_smooth(test_se, sm_w)
        assert_scores_match_labels(test_sm, test_y)
        tau_sm = threshold_from_val(_rolling_smooth(val_se, sm_w), "max")
        m_sm = evaluate_fn(test_y, test_sm, tau_sm)
        extended["period_smooth"].append(
            _aux_row(
                "acf_period_smooth",
                method_tag,
                m_sm,
                tau_sm,
                {"smooth_window": sm_w, "period": period},
            )
        )

def _s7_group_mad_norm(base_by_method, extended, values, labels, val_sl, test_y, values_syn, val_y_syn, mad_w, k_grid, device, batch_size, evaluate_fn, ) -> None:
    """Каузальный MAD и подбор k по синтетическому val."""
    # MAD-норма и сетка k на синтетическом val для каждого метода.
    for method_tag, dat in base_by_method.items():
        model = dat["model"]
        test_se = dat["test_se"]
        test_mad = causal_mad_normalize(test_se, mad_w)
        assert_scores_match_labels(test_mad, test_y)
        values_syn_val_se = score_from_recon(
            values_syn[val_sl],
            reconstruct_part(
                model,
                WindowDataset(values_syn, labels, val_sl, STRIDE_EVAL),
                batch_size=batch_size,
                device=device,
            ),
            "se",
        )
        syn_mad = causal_mad_normalize(values_syn_val_se, mad_w)
        # Перебор k по F1 на синтетическом val с MAD-нормировкой
        best_k, best_f1 = k_grid[0], -1.0
        # Сохранение лучшего k и метрик на test с тем же k.
        for k in k_grid:
            pred = (syn_mad >= k).astype(np.int64)
            f1 = f1_score(val_y_syn, pred, zero_division=0)
            if f1 > best_f1:
                best_f1, best_k = f1, k
        tau_m = float(best_k)
        m_mad = evaluate_fn(test_y, test_mad, tau_m)
        extended["mad_norm"].append(
            _aux_row(
                "mad_causal",
                method_tag,
                m_mad,
                tau_m,
                {
                    "mad_window": mad_w,
                    "mad_k": best_k,
                    "mad_k_grid": k_grid,
                },
            )
        )

def _s7_group_event_prf1(base_by_method, extended, test_y, evaluate_fn, ) -> None:
    """Событийные precision/recall/F1 при базовом tau."""
    # Событийные метрики при фиксированном tau с val-max.
    for method_tag, dat in base_by_method.items():
        test_se, tau, base_m = dat["test_se"], dat["tau"], dat["base_m"]
        ev = event_precision_recall_f1(test_y, test_se, tau)
        m_ev = {**base_m, **ev}
        extended["event_prf1"].append(
            _aux_row("event_prf1", method_tag, m_ev, tau)
        )

def _s7_group_adj_random(base_by_method, extended, test_y, n_rand, seed, ) -> None:
    """Сравнение adj_best_f1 с медианой по случайным score."""
    # Случайные uniform score как нижняя оценка adj_best_f1.
    for method_tag, dat in base_by_method.items():
        adj_rand = adj_best_f1_random_median(test_y, n_rand, seed)
        extended["adj_random"].append(
            {
                "variant": "adj_best_f1_random_median",
                "method": method_tag,
                "role": "auxiliary",
                "adj_best_f1_random_median": adj_rand,
                "n_seeds": n_rand,
                "adj_best_f1": dat["base_m"]["adj_best_f1"],
            }
        )



if not dry_run:
    safe_group('period_smooth', lambda: _s7_group_period_smooth(s7_base, s7_extended, s7_ctx['period'], test_y, eval_fn_198))
    safe_group('mad_norm', lambda: _s7_group_mad_norm(s7_base, s7_extended, ctx_198['values'], ctx_198['labels'], s7_ctx['val_sl'], test_y, s7_ctx['values_syn'], s7_ctx['val_y_syn'], s7_ctx['mad_w'], s7_ctx['k_grid'], device, batch_inf, eval_fn_198))
    safe_group('event_prf1', lambda: _s7_group_event_prf1(s7_base, s7_extended, test_y, eval_fn_198))
    safe_group('adj_random', lambda: _s7_group_adj_random(s7_base, s7_extended, test_y, s7_ctx['n_rand'], int(CONFIG['seed'])))
for g in ('period_smooth', 'mad_norm', 'event_prf1', 'adj_random'):
    df_g = NOTEBOOK_ARTIFACTS.get(f'extended_{g}')
    if df_g is not None and len(df_g):
        show_df(df_g, f'Auxiliary: {g}')
