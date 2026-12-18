# @title §2: сшивка оконных скоров по точкам (продолжение)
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
