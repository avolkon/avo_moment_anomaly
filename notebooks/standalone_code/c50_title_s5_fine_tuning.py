# @title §5: дообучение головы реконструкции на ряде 198
t_ft = time.perf_counter()
set_context('moment_ft_main', 198)
with timed('moment_reset_for_finetune'):
    model_ft = model_cache.reset_for_finetune()
spl = ctx_198['splits']
ft_res = finetune_head(
    model_ft,
    _ds(ctx_198['values'], ctx_198['labels'], spl['fit'], STRIDE_FIT, dry_run, True),
    _ds(ctx_198['values'], ctx_198['labels'], spl['val'], STRIDE_EVAL, dry_run),
    ctx_198['values'], spl['val'],
    FTConfig(max_epochs=max_epochs_main, batch_size=batch_ft, patience=3),
    device=device,
)
if dry_run or ft_res.history is None:
    NOTEBOOK_ARTIFACTS['ft_history'] = pd.DataFrame([{'epoch': 1, 'train_loss': 0.0, 'val_mse': 0.0}])
else:
    NOTEBOOK_ARTIFACTS['ft_history'] = pd.DataFrame(ft_res.history)
m_ft = _moment_metrics(
    model_ft, ctx_198['values'], ctx_198['labels'], spl,
    ctx_198['series'].anomaly, batch_inf, device, dry_run, 'MOMENT_large_head_ft',
)
metrics_main_rows.append(m_ft)
NOTEBOOK_ARTIFACTS['metrics_main'] = pd.DataFrame(metrics_main_rows)
timing_rows.append({'stage': 'moment_ft_main', 'seconds': time.perf_counter() - t_ft})
_save_test_scores_198()
