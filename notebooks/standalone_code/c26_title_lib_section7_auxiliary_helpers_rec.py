# @title lib: section7_auxiliary — helpers recon
def overlap_median_recon_scores(model, values: np.ndarray, labels: np.ndarray, part_slice: slice, stride: int, device: str, batch_size: int) -> np.ndarray:
    """Score SE при stride<512 и медиане реконструкций по точке."""
    from torch.utils.data import DataLoader
    ds = WindowDataset(values, labels, part_slice, stride)
    x = values[part_slice]
    length = len(x)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    recon_windows: list[np.ndarray] = []
    model.eval()
    import torch
    with torch.no_grad():
        for batch in loader:
            if len(batch) == 4:
                bx, input_mask, _, _ = batch
            else:
                bx, input_mask = (batch[0], batch[1])
            bx = bx.to(device).float()
            input_mask = input_mask.to(device)
            out = model(x_enc=bx, input_mask=input_mask)
            rec = out.reconstruction.detach().cpu().numpy()
            for i in range(rec.shape[0]):
                recon_windows.append(rec[i, 0, :])
    windows_arr = np.stack(recon_windows, axis=0)
    stitched = stitch_scores(windows_arr, ds.starts, length)
    assert len(stitched) == length
    se = score_from_recon(x, stitched, kind='se')
    assert len(se) == length
    return se

def adj_best_f1_random_median(y: np.ndarray, n_seeds: int, base_seed: int) -> float:
    """Медиана adjbestf1 по случайным score (uniform)."""
    n = len(y)
    vals = []
    for k in range(n_seeds):
        rng = np.random.default_rng(base_seed + k)
        s = rng.random(n)
        vals.append(adjbestf1(y, s))
    return float(np.median(vals))

def _aux_row(variant: str, method: str, metrics: dict, tau: float, extra: dict | None=None) -> dict:
    """Строка extended/working с role=auxiliary и базовыми полями."""
    row = {'variant': variant, 'method': method, 'role': 'auxiliary', 'tau': float(tau), **metrics}
    if extra:
        row.update(extra)
    return row

def _write_group_csv(_results_dir_unused, group: str, rows: list[dict]) -> None:
    """Сохраняет extended_{group}.csv в каталог результатов."""
    from pathlib import Path
    import pandas as pd

def _log_aux_error(_results_dir_unused, errors: list[dict], group: str, exc: BaseException) -> None:
    """Дописывает ошибку группы в aux_errors.json."""
    import json
    import traceback
    from pathlib import Path
    err = {'group': group, 'error': str(exc), 'traceback': traceback.format_exc()}
    errors.append(err)
    path = Path(_results_dir_unused) / 'aux_errors.json'
    payload = {'errors': errors, 'failed_groups': sorted({e['group'] for e in errors})}
