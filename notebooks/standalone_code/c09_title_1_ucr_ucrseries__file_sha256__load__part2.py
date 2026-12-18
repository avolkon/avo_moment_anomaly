# @title §1: загрузка рядов UCR и разбиение fit/val/test (продолжение)
def make_splits(
    series: UCRSeries,
    val_frac: float = VAL_FRAC_MAIN,
    main_series: bool = False,
) -> dict[str, slice]:
    """Строит хронологические срезы fit, val и test без пересечений.

    Для основного ряда 198 используются фиксированные границы из техдизайна.
    Для панели: val — последние val_frac train-префикса.

    Параметры:
        series: загруженный ряд UCR.
        val_frac: доля validation внутри train-префикса (для панели).
        main_series: если True и uid=198 — жёсткий split 0–40k / 40–50k / test.
    Возвращает:
        Словарь с ключами fit, val, test — объекты slice.
    """
    length = len(series.values)
    train_end = series.train_end
    if main_series and series.uid == 198:
        fit = slice(0, MAIN_FIT_END)
        val = slice(MAIN_FIT_END, MAIN_VAL_END)
        test = slice(MAIN_VAL_END, length)
    else:
        val_len = int(train_end * val_frac)
        val_len = max(1, val_len)
        fit_end = train_end - val_len
        fit = slice(0, fit_end)
        val = slice(fit_end, train_end)
        test = slice(train_end, length)
    a0, a1 = series.anomaly
    assert a0 >= test.start and a1 < test.stop
    assert series.labels[fit].sum() == 0
    assert series.labels[val].sum() == 0
    return {"fit": fit, "val": val, "test": test}


def prepare_series_context(
    uid: int, main_series: bool = False
) -> dict[str, Any]:
    """Готовит стандартизованный ряд, splits и датасеты для одного uid.

    Параметры:
        uid: id ряда UCR.
        main_series: жёсткий split для 198.
    Возвращает:
        Словарь с series, values, labels, splits, scaler.
    """
    series = load_ucr_series(uid=uid)
    splits = make_splits(series, main_series=main_series and uid == 198)
    scaler = fit_scaler(series.values, splits["fit"])
    values = transform_series(series.values, scaler)
    return {
        "series": series,
        "values": values,
        "labels": series.labels,
        "splits": splits,
        "scaler": scaler,
    }
