# @title §2: метрики детекции и синтетический val (продолжение)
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
