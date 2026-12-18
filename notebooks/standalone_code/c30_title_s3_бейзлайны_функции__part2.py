# @title §3: бейзлайны (продолжение)
def select_best_baseline(
    values: np.ndarray,
    val_slice: slice,
    fit_slice: slice,
    threshold_rule: str = "max",
    seed: int = SEED,
) -> str:
    """Выбирает BB по AUC-PR на val с синтетической аномалией."""
    best_method, rows = bb_selection_val_rows(
        values, val_slice, fit_slice, seed=seed
    )
    write_bb_selection_val_report(rows, best_method)
    return best_method


def evaluate_baseline_on_test(
    method: str,
    values: np.ndarray,
    labels: np.ndarray,
    splits: dict,
    anomaly_global: tuple[int, int],
    threshold_rule: str = "max",
) -> dict:
    """Оценивает бейзлайн на тесте с порогом по val.

    Параметры:
        method: имя бейзлайна.
        values: стандартизованный ряд.
        labels: метки ряда.
        splits: fit, val, test.
        anomaly_global: границы аномалии.
        threshold_rule: правило порога.
    Возвращает:
        Словарь метрик evaluate_scores плюс method.
    """
    scores = compute_baseline_scores(method, values, splits["fit"])
    val_s = scores[splits["val"]]
    tau = threshold_from_val(val_s, threshold_rule)
    test_s = scores[splits["test"]]
    test_y = labels[splits["test"]]
    m = evaluate_scores(
        test_y,
        test_s,
        tau,
        anomaly_global=anomaly_global,
        test_start=splits["test"].start,
    )
    m["method"] = method
    return m
