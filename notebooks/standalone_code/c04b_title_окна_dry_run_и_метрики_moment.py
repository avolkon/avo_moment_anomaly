# @title Вспомогательные окна для dry-run и метрики MOMENT по сплитам
class LimitedWindowDataset(WindowDataset):
    """Ограничение числа окон для dry-run."""

    def __init__(self, *args, max_windows: int | None=None, **kwargs):
        """Опционально обрезает список окон до max_windows."""
        super().__init__(*args, **kwargs)
        if max_windows is not None and len(self.starts) > max_windows:
            self.starts = self.starts[:max_windows]

    def __len__(self) -> int:
        """Число окон после возможного обрезания."""
        return len(self.starts)

def _ds(values, labels, sl, stride, dry_run: bool, limit_train: bool=False):
    """WindowDataset с укорочением окон в dry-run."""
    if dry_run and limit_train:
        start = sl.start or 0
        end = min(sl.stop, start + 1024)
        sl = slice(start, end)
    mw = 2 if dry_run and limit_train else None
    return LimitedWindowDataset(values, labels, sl, stride, max_windows=mw)

def _moment_metrics(model, values, labels, splits, anomaly, batch_size, device, dry_run, method_name):
    """Метрики MOMENT на test с порогом max по val."""
    if dry_run:
        rng = np.random.default_rng(abs(method_name.__hash__()) % 2 ** 31)
        val_scores = rng.random(splits['val'].stop - splits['val'].start)
        test_scores = rng.random(splits['test'].stop - splits['test'].start)
        runtime = 0.01
    else:
        val_scores, test_scores, runtime = moment_scores_for_splits(model, values, labels, splits, STRIDE_FIT, STRIDE_EVAL, batch_size=batch_size, device=device)
    tau = threshold_from_val(val_scores, 'max')
    m = evaluate_scores(labels[splits['test']], test_scores, tau, anomaly_global=anomaly, test_start=splits['test'].start)
    m['method'] = method_name
    m['runtime_s'] = runtime
    return m
def _save_test_scores_198() -> None:
    '''Сохраняет SE на test 198 для графиков ZS и FT.'''
    test_sl = ctx_198['splits']['test']
    if dry_run:
        n_test = test_sl.stop - (test_sl.start or 0)
        rng = np.random.default_rng(42)
        NOTEBOOK_ARTIFACTS['moment_test_scores_198'] = {
            'zs_se': rng.random(n_test).astype(np.float32),
            'ft_se': rng.random(n_test).astype(np.float32),
            'tau_zs': 0.5, 'tau_ft': 0.5,
            'test_start': int(test_sl.start or 0),
        }
        return
    values, labels, splits = ctx_198['values'], ctx_198['labels'], ctx_198['splits']
    tds = WindowDataset(values, labels, test_sl, STRIDE_EVAL)
    test_recon_zs = reconstruct_part(model_zs, tds, batch_inf, device)
    test_recon_ft = reconstruct_part(model_ft, tds, batch_inf, device)
    zs_scores = score_from_recon(values[test_sl], test_recon_zs, 'se')
    ft_scores = score_from_recon(values[test_sl], test_recon_ft, 'se')
    val_sl = splits['val']
    val_ds = WindowDataset(values, labels, val_sl, STRIDE_EVAL)
    val_recon_zs = reconstruct_part(model_zs, val_ds, batch_inf, device)
    val_recon_ft = reconstruct_part(model_ft, val_ds, batch_inf, device)
    tau_zs = threshold_from_val(score_from_recon(values[val_sl], val_recon_zs, 'se'), 'max')
    tau_ft = threshold_from_val(score_from_recon(values[val_sl], val_recon_ft, 'se'), 'max')
    NOTEBOOK_ARTIFACTS['moment_test_scores_198'] = {
        'zs_se': zs_scores.astype(np.float32), 'ft_se': ft_scores.astype(np.float32),
        'tau_zs': float(tau_zs), 'tau_ft': float(tau_ft),
        'test_start': int(test_sl.start or 0),
    }
    bb_scores = compute_baseline_scores(bb_method, values, splits['fit'])[test_sl]
    sig_rows.extend(series_198_auxiliary_rows(
        values, labels, splits, zs_scores, ft_scores, bb_scores,
        test_recon_zs, test_recon_ft, tds,
    ))
