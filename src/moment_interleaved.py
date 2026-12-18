"""Interleaved-маскирование (4 прохода) для score раздела 7."""

from __future__ import annotations

from typing import List

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.windows import WindowDataset, stitch_window_predictions

PATCH_LEN = 8
N_PASSES = 4

# 4-pass masking: каждый патч скрыт ровно в одном проходе — честный recon-SE.
# Score точки берём только из прохода, где её патч замаскирован.
# stitch в конце согласует перекрывающиеся окна WindowDataset с обычным ZS.


def _patch_mask_tensor(
    batch: int, pass_id: int, n_patches: int, device
) -> torch.Tensor:
    """Маска патчей: 0 — скрытый патч в проходе pass_id."""
    m = torch.ones(batch, n_patches, device=device, dtype=torch.float32)
    # Шахматное маскирование i % N_PASSES — полное покрытие патчей за цикл.
    for i in range(n_patches):
        if i % N_PASSES == pass_id:
            m[:, i] = 0.0
    return m


@torch.no_grad()
def interleaved_scores_part(
    model,
    dataset: WindowDataset,
    batch_size: int = 32,
    device: str | None = None,
) -> np.ndarray:
    """Score точек: SE из прохода, где патч точки скрыт (patch_idx % 4).

    Параметры:
        model: MOMENT eval.
        dataset: окна части ряда.
        batch_size: размер батча.
        device: устройство.
    Возвращает:
        Массив score длины части ряда.
    """
    # Четыре прохода с масками; score точки из «своего» прохода.
    model.eval()
    if device is None:
        device = next(model.parameters()).device.type
        device = "cuda" if device == "cuda" else "cpu"

    # shuffle=False — порядок окон должен совпасть со stitch по индексам.
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    score_windows: List[np.ndarray] = []

    for batch in loader:
        if len(batch) == 4:
            x, input_mask, _, _ = batch
        else:
            x, input_mask = batch[0], batch[1]
        x = x.to(device).float()
        input_mask = input_mask.to(device)
        bsz, _, seq_len = x.shape
        n_patches = seq_len // PATCH_LEN
        merged = np.zeros((bsz, seq_len), dtype=np.float64)
        filled = np.zeros((bsz, seq_len), dtype=np.float64)
        # filled<0.5 — точка ещё не получила SE из «своего» прохода.

        for pass_id in range(N_PASSES):
            pmask = _patch_mask_tensor(bsz, pass_id, n_patches, device)
            mask_pts = pmask.repeat_interleave(PATCH_LEN, dim=1)
            # mask_pts в точках — API MOMENT ожидает маску длины seq_len.
            out = model(x_enc=x, input_mask=input_mask, mask=mask_pts.long())
            rec = out.reconstruction.detach().cpu().numpy()
            se = (x.detach().cpu().numpy() - rec) ** 2
            se = se[:, 0, :]
            # Двойной цикл bi,t — явное правило выбора прохода для patch_idx.
            for bi in range(bsz):
                for t in range(seq_len):
                    if (t // PATCH_LEN) % N_PASSES == pass_id and filled[
                        bi, t
                    ] < 0.5:
                        merged[bi, t] = se[bi, t]
                        filled[bi, t] = 1.0
        for i in range(bsz):
            score_windows.append(merged[i])

    windows_arr = np.stack(score_windows, axis=0)
    return stitch_window_predictions(
        windows_arr, dataset.length_part, seq_len=dataset.seq_len
    )
