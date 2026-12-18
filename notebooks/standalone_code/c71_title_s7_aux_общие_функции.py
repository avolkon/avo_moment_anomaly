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


