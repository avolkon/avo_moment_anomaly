# @title §2: сшивка оконных скоров по точкам
def stitch_scores_fixed(
    per_window: List[np.ndarray], dataset: WindowDataset, length: int
) -> np.ndarray:
    """Склеивает score окон; упрощённая версия для списка окон по датасету.

    Параметры:
        per_window: список массивов длины seq_len.
        dataset: WindowDataset с starts.
        length: длина части.
    Возвращает:
        Склеенный 1d score.
    """
    acc = np.zeros(length, dtype=np.float64)
    cnt = np.zeros(length, dtype=np.float64)
    seq_len = dataset.seq_len
    for scores, start_local in zip(per_window, dataset.starts):
        s = int(start_local)
        valid_len = min(seq_len, length - s)
        seg = scores[-valid_len:] if len(scores) >= valid_len else scores
        acc[s : s + valid_len] += seg[:valid_len]
        cnt[s : s + valid_len] += 1.0
    assert np.all(cnt > 0)
    return (acc / cnt).astype(np.float64)


def test_window_owner_indices(
    dataset: WindowDataset, length: int
) -> np.ndarray:
    """Для бутстрэпа: индекс окна-«владельца» для каждой точки части.

    Первое окно, покрывающее точку t, владеет t; хвостовое окно — остатком.

    Параметры:
        dataset: датасет тестовых окон.
        length: длина тестовой части.
    Возвращает:
        Массив длины length с индексами окон.
    """
    owners = np.full(length, -1, dtype=np.int64)
    seq_len = dataset.seq_len
    for win_idx, start in enumerate(dataset.starts):
        s = int(start)
        e = min(s + seq_len, length)
        for t in range(s, e):
            if owners[t] < 0:
                owners[t] = win_idx
    assert np.all(owners >= 0)
    return owners


def score_from_recon(
    x: np.ndarray, x_hat: np.ndarray, kind: str = "se", smooth: int = 1
) -> np.ndarray:
    """Считает пошаговый anomaly score из ряда и реконструкции.

    Параметры:
        x: наблюдаемый ряд.
        x_hat: реконструкция той же длины.
        kind: "se" (квадрат ошибки), "ae" (модуль), "window_mse" не здесь.
        smooth: если > 1 — центрированное скользящее среднее по score.
    Возвращает:
        Массив score той же длины, что x.
    """
    if kind == "se":
        s = (x - x_hat) ** 2
    elif kind == "ae":
        s = np.abs(x - x_hat)
    else:
        raise ValueError(f"Неизвестный kind score: {kind}")
    if smooth > 1:
        kernel = np.ones(smooth, dtype=np.float64) / smooth
        s = np.convolve(s, kernel, mode="same")
    return s.astype(np.float64)


def threshold_from_val(val_scores: np.ndarray, rule: str = "max") -> float:
    """Возвращает порог аномальности только по score validation-части.

    Параметры:
        val_scores: score точек validation (без аномалий по разметке UCR).
        rule: "max", "q999", "q99" или "mean3std".
    Возвращает:
        Порог tau; на тесте аномалия при score >= tau.
    """
    rules = {
        "max": lambda s: float(np.max(s)),
        "q999": lambda s: float(np.quantile(s, 0.999)),
        "q99": lambda s: float(np.quantile(s, 0.99)),
        "mean3std": lambda s: float(np.mean(s) + 3 * np.std(s)),
    }
    if rule not in rules:
        raise ValueError(f"Неизвестное правило порога: {rule}")
    return rules[rule](val_scores)


def window_mse_score(
    x: np.ndarray, x_hat: np.ndarray, win: int = 512
) -> np.ndarray:
    """MSE по скользящему окну, разнесённое на каждую точку.

    Параметры:
        x: наблюдаемый ряд.
        x_hat: реконструкция.
        win: длина окна усреднения SE.
    Возвращает:
        Score на каждой точке.
    """
    se = (x - x_hat) ** 2
    kernel = np.ones(win, dtype=np.float64) / win
    return np.convolve(se, kernel, mode="same").astype(np.float64)


def _connected_segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """Список (start, end) включительно для связных True-сегментов."""
    mask = np.asarray(mask, dtype=bool)
    segs: list[tuple[int, int]] = []
    i = 0
    n = len(mask)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and mask[j + 1]:
            j += 1
        segs.append((i, j))
        i = j + 1
    return segs



def event_precision_recall_f1(
    y_true: np.ndarray, scores: np.ndarray, tau: float
) -> dict[str, float]:
    """Событие=аномалия; детект при точке ≥ τ; FP — pred вне y."""
    y = np.asarray(y_true).astype(np.int64) > 0
    pred = np.asarray(scores, dtype=np.float64) >= tau
    anomaly_events = _connected_segments(y)
    detected = 0
    for a0, a1 in anomaly_events:
        if np.any(pred[a0 : a1 + 1]):
            detected += 1
    n_events = len(anomaly_events)
    recall = detected / n_events if n_events else 0.0
    pred_segs = _connected_segments(pred)
    fp = 0
    for p0, p1 in pred_segs:
        if not np.any(y[p0 : p1 + 1]):
            fp += 1
    tp_events = detected
    precision = tp_events / (tp_events + fp) if tp_events + fp else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )
    return {
        "event_precision": float(precision),
        "event_recall": float(recall),
        "event_f1": float(f1),
        "n_anomaly_events": float(n_events),
        "n_fp_events": float(fp),
    }
