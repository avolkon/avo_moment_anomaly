# @title §7: сетка «скор × порог» и рабочая точка на val
def build_score_variants(x: np.ndarray, x_hat: np.ndarray, interleaved_scores: np.ndarray | None=None) -> Dict[str, np.ndarray]:
    """Строит варианты score для основного ряда.

    Параметры:
        x: наблюдаемый ряд части.
        x_hat: реконструкция.
        interleaved_scores: опционально score из 4-pass masking.
    Возвращает:
        Словарь kind -> score.
    """
    out = {'se': score_from_recon(x, x_hat, kind='se'), 'ae': score_from_recon(x, x_hat, kind='ae'), 'se_smooth64': score_from_recon(x, x_hat, kind='se', smooth=64), 'window_mse': window_mse_score(x, x_hat, win=512)}
    if interleaved_scores is not None:
        out['interleaved'] = interleaved_scores
    return out

def select_best_score_threshold_val(val_y_syn: np.ndarray, score_variants_val: Dict[str, np.ndarray]) -> tuple[str, str]:
    """Лучшая пара score×порог по F1 на val (метки и score с синтетикой).

    Параметры:
        val_y_syn: метки validation с синтетической аномалией.
        score_variants_val: score на val, посчитанные на ряду со вставкой.
    Возвращает:
        (kind, threshold_rule).
    """
    best = ('se', 'max')
    best_f1 = -1.0
    for kind, s in score_variants_val.items():
        for rule in THRESHOLD_RULES:
            tau = threshold_from_val(s, rule)
            pred = (s >= tau).astype(np.int64)
            f1 = f1_score(val_y_syn, pred, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best = (kind, rule)
    return best

def grid_extended_rows(method_tag: str, val_scores_map: Dict[str, np.ndarray], test_scores_map: Dict[str, np.ndarray], test_y: np.ndarray, evaluate_fn) -> List[Dict[str, Any]]:
    """Формирует строки таблицы extended для всех пар score×порог на тесте.

    Параметры:
        method_tag: ZS или FT.
        val_scores_map: score на val по kind.
        test_scores_map: score на test по kind.
        test_y: метки теста.
        evaluate_fn: функция оценки метрик.
    Возвращает:
        Список словарей-строк.
    """
    rows = []
    adj_cache: dict[str, float] = {}
    for kind, rule in itertools.product(SCORE_KINDS, THRESHOLD_RULES):
        if kind not in val_scores_map:
            continue
        tau = threshold_from_val(val_scores_map[kind], rule)
        if kind not in adj_cache:
            adj_cache[kind] = float(adjbestf1(test_y, test_scores_map[kind]))
        m = evaluate_fn(test_y, test_scores_map[kind], tau, adj_cache[kind])
        rows.append({'method': method_tag, 'score_kind': kind, 'threshold_rule': rule, **m})
    return rows

def _patch_mask_tensor(batch: int, pass_id: int, n_patches: int, device) -> torch.Tensor:
    """Маска патчей: 0 — скрытый патч в проходе pass_id."""
    m = torch.ones(batch, n_patches, device=device, dtype=torch.float32)
    for i in range(n_patches):
        if i % N_PASSES == pass_id:
            m[:, i] = 0.0
    return m

@torch.no_grad()
def interleaved_scores_part(model, dataset: WindowDataset, batch_size: int=32, device: str | None=None) -> np.ndarray:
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
        device = 'cuda' if device == 'cuda' else 'cpu'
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
                    if t // PATCH_LEN % N_PASSES == pass_id and filled[bi, t] < 0.5:
                        merged[bi, t] = se[bi, t]
                        filled[bi, t] = 1.0
        for i in range(bsz):
            score_windows.append(merged[i])
    windows_arr = np.stack(score_windows, axis=0)
    return stitch_window_predictions(windows_arr, dataset.length_part, seq_len=dataset.seq_len)



def eval_fn_198(y, s, tau, adj_best_f1_value=None):
    '''Считает метрики детекции для ряда 198 через evaluate_scores.'''
    return evaluate_scores(
        y, s, tau,
        anomaly_global=ctx_198['series'].anomaly,
        test_start=ctx_198['splits']['test'].start,
        adj_best_f1_value=adj_best_f1_value,
    )

t_ext = time.perf_counter()
set_context('extended_section7', 198)
if dry_run:
    ext_rows = [{'method': 'dry_run', 'score_kind': 'se', 'threshold_rule': 'max'}]
    s7_selected_rows = []
else:
    ext_rows, sel = run_extended_section7(
        ctx_198['values'], ctx_198['labels'], ctx_198['splits'],
        ctx_198['series'].anomaly, model_cache.reset_zero_shot(), model_ft,
        device, batch_inf, int(CONFIG['seed']), eval_fn_198,
    )
    s7_selected_rows = sel
NOTEBOOK_ARTIFACTS['extended_score_threshold'] = pd.DataFrame(ext_rows)
if s7_selected_rows:
    NOTEBOOK_ARTIFACTS['extended_selected'] = pd.DataFrame(s7_selected_rows)
timing_rows.append({'stage': 'extended_section7', 'seconds': time.perf_counter() - t_ext})
show_df(NOTEBOOK_ARTIFACTS['extended_score_threshold'].head(12), 'Сетка score×порог (первые строки)')
