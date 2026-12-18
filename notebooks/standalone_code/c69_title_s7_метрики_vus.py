# @title §7: VUS (range-AUC) — локальный расчёт и бэкенд tsad


def _sliding_range_auc(
    y_true: np.ndarray,
    scores: np.ndarray,
    window: int,
    curve: str,
) -> float:
    """Среднее AUC по скользящим окнам длины window (range-AUC)."""
    y = np.asarray(y_true).astype(np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n = len(y)
    if window <= 0 or n < window or y.sum() == 0:
        return float("nan")
    vals = []
    step = max(1, window // 4)
    for start in range(0, n - window + 1, step):
        yt = y[start : start + window]
        sc = s[start : start + window]
        if len(np.unique(yt)) < 2:
            continue
        if curve == "roc":
            fpr, tpr, _ = roc_curve(yt, sc)
            vals.append(auc(fpr, tpr))
        else:
            prec, rec, _ = precision_recall_curve(yt, sc)
            vals.append(auc(rec, prec))
    return float(np.mean(vals)) if vals else float("nan")


def _tsad_vus_metrics():
    """Загружает tsad.vus.metrics, если пакет установлен."""
    try:
        return importlib.import_module("tsad.vus.metrics")
    except ImportError:
        return None


def vus_roc(
    y_true: np.ndarray,
    scores: np.ndarray,
    max_window: int | None = None,
) -> float:
    """VUS-ROC (range-AUC): медиана AUC по окнам до max_window."""
    mod = _tsad_vus_metrics()
    if mod is not None:
        return float(mod.get_range_vus_roc(y_true, scores, max_window or 100))
    w = max_window or min(500, max(50, len(y_true) // 20))
    return _sliding_range_auc(y_true, scores, w, "roc")


def vus_pr(
    y_true: np.ndarray,
    scores: np.ndarray,
    max_window: int | None = None,
) -> float:
    """VUS-PR (range-AUC-PR) через tsad или локальный fallback."""
    mod = _tsad_vus_metrics()
    if mod is not None:
        return float(mod.get_range_vus_pr(y_true, scores, max_window or 100))
    w = max_window or min(500, max(50, len(y_true) // 20))
    return _sliding_range_auc(y_true, scores, w, "pr")


def vus_backend_name() -> str:
    """Имя бэкенда VUS для отчёта."""
    if importlib.util.find_spec("tsad") is not None:
        return "tsad"
    return "paparrizos_range_auc_local"