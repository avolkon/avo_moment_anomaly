# @title §7: вспомогательные проверки — общие функции
def _rolling_smooth(x: np.ndarray, window: int) -> np.ndarray:
    """Скользящее среднее с каузальным окном (только прошлое)."""
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    for t in range(len(x)):
        seg = x[max(0, t - window + 1) : t + 1]
        out[t] = float(np.mean(seg))
    return out


def causal_mad_normalize(scores: np.ndarray, window: int) -> np.ndarray:
    """Каузальная нормализация: (s − median) / (1.4826·MAD)."""
    s = np.asarray(scores, dtype=np.float64)
    out = np.zeros_like(s)
    for t in range(len(s)):
        seg = s[max(0, t - window + 1) : t + 1]
        med = float(np.median(seg))
        mad = float(np.median(np.abs(seg - med)))
        out[t] = (s[t] - med) / (1.4826 * mad + 1e-08)
    return out


def downsample_block(
    values: np.ndarray, labels: np.ndarray, factor: int
) -> tuple[np.ndarray, np.ndarray]:
    """Даунсэмпл ×factor: среднее значений, метка блока = max."""
    n = len(values) // factor * factor
    v = values[:n].reshape(-1, factor).mean(axis=1)
    lab = labels[:n].reshape(-1, factor).max(axis=1)
    return (v, lab)


def upsample_repeat(x: np.ndarray, factor: int, target_len: int) -> np.ndarray:
    """Разворачивает ряд повтором; хвост дополняется последним значением."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if factor < 1:
        raise ValueError("factor должен быть >= 1")
    if target_len < 0:
        raise ValueError("target_len должен быть >= 0")
    if target_len == 0:
        return np.zeros(0, dtype=np.float64)
    if len(x) == 0:
        return np.zeros(target_len, dtype=np.float64)
    rep = np.repeat(x, factor)
    if len(rep) < target_len:
        tail = np.full(target_len - len(rep), rep[-1], dtype=np.float64)
        rep = np.concatenate([rep, tail])
    elif len(rep) > target_len:
        rep = rep[:target_len]
    assert (
        len(rep) == target_len
    ), f"upsample_repeat: {len(rep)} != {target_len}"
    return rep


def align_scores_to_length(
    scores: np.ndarray, target_len: int, fill: str = "last"
) -> np.ndarray:
    """Приводит score к длине меток (обрезка или дополнение хвоста)."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(s) == target_len:
        return s
    if len(s) > target_len:
        return s[:target_len].copy()
    if fill == "last":
        pad_val = float(s[-1]) if len(s) else 0.0
    elif fill == "zero":
        pad_val = 0.0
    else:
        raise ValueError(f"unknown fill={fill}")
    out = np.concatenate(
        [s, np.full(target_len - len(s), pad_val, dtype=np.float64)]
    )
    assert len(out) == target_len
    return out


def assert_scores_match_labels(scores: np.ndarray, labels: np.ndarray) -> None:
    """Проверка длины score и меток."""
    if len(scores) != len(labels):
        raise ValueError(
            f"score and label must have the same length: "
            f"{len(scores)} vs {len(labels)}"
        )


def discord_scores(
    train: np.ndarray, test: np.ndarray, period: int, stride: int | None = None
) -> np.ndarray:
    """Z-норм окон: расстояние до ближайшего соседа в train."""
    if stride is None:
        stride = max(1, period // 2)
    period = max(2, int(period))

    def _embed(series: np.ndarray) -> np.ndarray:
        """Векторизация подпоследовательностей с Z-нормировкой по окну."""
        vecs = []
        for start in range(0, len(series) - period + 1, stride):
            seg = series[start : start + period]
            seg = (seg - seg.mean()) / (seg.std() + 1e-08)
            vecs.append(seg)
        return np.stack(vecs, axis=0) if vecs else np.zeros((0, period))

    lib = _embed(train)
    if lib.shape[0] == 0:
        return np.zeros(len(test), dtype=np.float64)
    scores = np.zeros(len(test), dtype=np.float64)
    for t in range(len(test) - period + 1):
        seg = test[t : t + period]
        seg = (seg - seg.mean()) / (seg.std() + 1e-08)
        d = np.min(np.linalg.norm(lib - seg, axis=1))
        scores[t : t + period] = np.maximum(scores[t : t + period], d)
    if len(test) >= period:
        nz = scores[scores > 0]
        med = float(np.nanmedian(nz)) if np.any(scores > 0) else 0.0
        scores[scores == 0] = med
    return scores



def overlap_median_recon_scores(
    model,
    values: np.ndarray,
    labels: np.ndarray,
    part_slice: slice,
    stride: int,
    device: str,
    batch_size: int,
) -> np.ndarray:
    """Score SE при stride<512 и медиане реконструкций по точке."""
    ds = WindowDataset(values, labels, part_slice, stride)
    x = values[part_slice]
    length = len(x)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    recon_windows: list[np.ndarray] = []
    model.eval()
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
    se = score_from_recon(x, stitched, kind="se")
    assert len(se) == length
    return se


def adj_best_f1_random_median(
    y: np.ndarray, n_seeds: int, base_seed: int
) -> float:
    """Медиана adjbestf1 по случайным score (uniform)."""
    n = len(y)
    vals = []
    for k in range(n_seeds):
        rng = np.random.default_rng(base_seed + k)
        s = rng.random(n)
        vals.append(adjbestf1(y, s))
    return float(np.median(vals))


def _aux_row(
    variant: str,
    method: str,
    metrics: dict,
    tau: float,
    extra: dict | None = None,
) -> dict:
    """Строка extended/working с role=auxiliary и базовыми полями."""
    row = {
        "variant": variant,
        "method": method,
        "role": "auxiliary",
        "tau": float(tau),
        **metrics,
    }
    if extra:
        row.update(extra)
    return row
