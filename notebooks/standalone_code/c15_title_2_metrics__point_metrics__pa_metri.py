# @title §2: метрики детекции и синтетический val
def _point_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Точечные precision, recall и F1."""
    return {
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }


def _pa_metrics(y: np.ndarray, s: np.ndarray, tau: float) -> dict[str, float]:
    """Метрики с point-adjustment при пороге tau."""
    y_pred = (s >= tau).astype(np.int64)
    y_adj = adjust_predicts(
        score=s,
        label=(y > 0).astype(np.float64),
        pred=y_pred,
        threshold=None,
        calc_latency=False,
    ).astype(np.int64)
    tp = np.sum(y_adj * y)
    fp = np.sum(y_adj * (1 - y))
    fn = np.sum((1 - y_adj) * y)
    precision = tp / (tp + fp + 1e-05)
    recall = tp / (tp + fn + 1e-05)
    f1 = 2 * precision * recall / (precision + recall + 1e-05)
    return {
        "pa_precision": float(precision),
        "pa_recall": float(recall),
        "pa_f1": float(f1),
    }


def evaluate_scores(
    y: np.ndarray,
    s: np.ndarray,
    tau: float,
    anomaly_global: tuple[int, int] | None = None,
    test_start: int | None = None,
    adj_best_f1_value: float | None = None,
) -> dict[str, Any]:
    """Считает набор метрик для одной тестовой части.

    Параметры:
        y: метки 0/1 тестовой части.
        s: anomaly score той же длины.
        tau: порог с validation.
        anomaly_global: глобальные границы аномалии для UCR-hit.
        test_start: глобальный индекс начала test.
        adj_best_f1_value: если задано, не пересчитывать adjbestf1.
    Возвращает:
        Словарь метрик.
    """
    y = np.asarray(y).astype(np.int64)
    s = np.asarray(s).astype(np.float64)
    pred = (s >= tau).astype(np.int64)
    if adj_best_f1_value is not None:
        adj = float(adj_best_f1_value)
    else:
        with timed("metric_adjbestf1", n_test_points=len(y)):
            adj = float(adjbestf1(y, s))
    out: dict[str, Any] = {
        "tau": float(tau),
        "adj_best_f1": adj,
        **_point_metrics(y, pred),
    }
    if len(np.unique(y)) > 1:
        out["auc_roc"] = float(roc_auc_score(y, s))
        out["auc_pr"] = float(average_precision_score(y, s))
    else:
        out["auc_roc"] = float("nan")
        out["auc_pr"] = float("nan")
    out.update(_pa_metrics(y, s, tau))
    if anomaly_global is not None and test_start is not None:
        a0, a1 = anomaly_global
        loc_start = a0 - test_start
        loc_end = a1 - test_start
        lo = max(0, loc_start - 100)
        hi = min(len(s) - 1, loc_end + 100)
        peak = int(np.argmax(s))
        out["ucr_hit"] = int(lo <= peak <= hi)
    else:
        out["ucr_hit"] = 0
    return out


def metrics_self_check() -> dict[str, bool]:
    """Самопроверка метрик на игрушечных score.

    Возвращает:
        Словарь passed -> bool по проверкам.
    """
    n = 200
    y = np.zeros(n, dtype=np.int64)
    y[100:120] = 1
    s_perfect = y.astype(np.float64) + np.random.default_rng(0).normal(
        0, 0.01, n
    )
    s_perfect = np.clip(s_perfect, 0, None)
    m_perfect = evaluate_scores(y, s_perfect, tau=0.5)
    checks = {
        "perfect_auc_pr": m_perfect["auc_pr"] > 0.99,
        "perfect_pa_f1": m_perfect["pa_f1"] > 0.99,
    }
    s_random = np.random.default_rng(1).random(n)
    m_rand = evaluate_scores(y, s_random, tau=np.median(s_random))
    checks["random_auc_near_half"] = 0.3 < m_rand["auc_roc"] < 0.7
    return checks


def inject_reversed_anomaly(
    values: np.ndarray,
    labels: np.ndarray,
    fragment_len: int = 800,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Вставляет обращённый по времени отрезок как синтетическую аномалию.

    Параметры:
        values: копия ряда (обычно val-часть).
        labels: копия меток (изначально нули).
        fragment_len: длина вставляемого отрезока.
        seed: seed выбора позиции вставки.
    Возвращает:
        (values_new, labels_new) с одной аномальной зоной.
    """
    values = values.copy()
    labels = labels.copy()
    rng = np.random.default_rng(seed)
    length = len(values)
    if fragment_len >= length:
        raise ValueError("fragment_len должен быть меньше длины ряда")
    pos = int(rng.integers(0, length - fragment_len))
    fragment = values[pos : pos + fragment_len]
    values[pos : pos + fragment_len] = fragment[::-1]
    labels[pos : pos + fragment_len] = 1
    return (values, labels)



def values_with_synthetic_val(
    values: np.ndarray,
    val_slice: slice,
    fragment_len: int = 800,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Копия полного ряда с синтетической аномалией только на validation.

    Параметры:
        values: стандартизованный ряд.
        val_slice: срез validation.
        fragment_len: длина вставки.
        seed: seed позиции.
    Возвращает:
        (values_syn, val_labels_syn) — метки только для val-части.
    """
    val_x = values[val_slice].copy()
    val_y = np.zeros(len(val_x), dtype=np.int64)
    val_x_syn, val_y_syn = inject_reversed_anomaly(
        val_x, val_y, fragment_len=fragment_len, seed=seed
    )
    out = values.copy()
    out[val_slice] = val_x_syn
    return (out, val_y_syn)
