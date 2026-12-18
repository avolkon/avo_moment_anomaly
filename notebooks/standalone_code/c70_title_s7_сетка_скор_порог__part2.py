# @title §7: сетка «скор × порог» и рабочая точка на val (продолжение)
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
    model.eval()
    if device is None:
        device = next(model.parameters()).device.type
        device = "cuda" if device == "cuda" else "cpu"
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    score_windows: List[np.ndarray] = []
    for batch in loader:
        if len(batch) == 4:
            x, input_mask, _, _ = batch
        else:
            x, input_mask = (batch[0], batch[1])
        x = x.to(device).float()
        input_mask = input_mask.to(device)
        bsz, _, seq_len = x.shape
        n_patches = seq_len // PATCH_LEN
        merged = np.zeros((bsz, seq_len), dtype=np.float64)
        filled = np.zeros((bsz, seq_len), dtype=np.float64)
        for pass_id in range(N_PASSES):
            pmask = _patch_mask_tensor(bsz, pass_id, n_patches, device)
            mask_pts = pmask.repeat_interleave(PATCH_LEN, dim=1)
            out = model(x_enc=x, input_mask=input_mask, mask=mask_pts.long())
            rec = out.reconstruction.detach().cpu().numpy()
            se = (x.detach().cpu().numpy() - rec) ** 2
            se = se[:, 0, :]
            for bi in range(bsz):
                for t in range(seq_len):
                    if (
                        t // PATCH_LEN % N_PASSES == pass_id
                        and filled[bi, t] < 0.5
                    ):
                        merged[bi, t] = se[bi, t]
                        filled[bi, t] = 1.0
        for i in range(bsz):
            score_windows.append(merged[i])
    windows_arr = np.stack(score_windows, axis=0)
    return stitch_window_predictions(
        windows_arr, dataset.length_part, seq_len=dataset.seq_len
    )



def eval_fn_198(y, s, tau, adj_best_f1_value=None):
    """Считает метрики детекции для ряда 198 через evaluate_scores."""
    return evaluate_scores(
        y,
        s,
        tau,
        anomaly_global=ctx_198["series"].anomaly,
        test_start=ctx_198["splits"]["test"].start,
        adj_best_f1_value=adj_best_f1_value,
    )


t_ext = time.perf_counter()
set_context("extended_section7", 198)
model_ft_198 = model_cache.reset_for_finetune()
model_ft_198.load_state_dict(model_ft_198_state)
model_ft_198.eval()
ext_rows, sel = run_extended_section7(
    ctx_198["values"],
    ctx_198["labels"],
    ctx_198["splits"],
    ctx_198["series"].anomaly,
    model_cache.reset_zero_shot(),
    model_ft_198,
    device,
    batch_inf,
    int(CONFIG["seed"]),
    eval_fn_198,
)
s7_selected_rows = sel
NOTEBOOK_ARTIFACTS["extended_score_threshold"] = pd.DataFrame(ext_rows)
if s7_selected_rows:
    NOTEBOOK_ARTIFACTS["extended_selected"] = pd.DataFrame(s7_selected_rows)
timing_rows.append(
    {
        "stage": "extended_section7",
        "seconds": time.perf_counter() - t_ext,
    }
)
show_df(
    NOTEBOOK_ARTIFACTS["extended_score_threshold"],
    "Сетка score×порог",
)
