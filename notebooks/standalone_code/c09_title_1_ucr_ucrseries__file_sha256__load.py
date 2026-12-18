# @title §1: загрузка рядов UCR и разбиение fit/val/test
@dataclass
class UCRSeries:
    """Один ряд UCR с разметкой и метаданными из имени файла.

    Атрибуты:
        uid: идентификатор ряда в архиве.
        name: короткое имя ряда.
        values: значения ряда float64.
        labels: метки аномалии 0/1 int8.
        train_end: индекс конца train-префикса (эксклюзивно).
        anomaly: кортеж (start, end) аномалии, 0-based включительно.
        sha256: хэш файла данных.
        path: путь к исходному txt.
    """

    uid: int
    name: str
    values: np.ndarray
    labels: np.ndarray
    train_end: int
    anomaly: tuple[int, int]
    sha256: str
    path: Path


def _file_sha256(path: Path) -> str:
    """Считает sha256 содержимого файла.

    Параметры:
        path: путь к файлу.
    Возвращает:
        Шестнадцатеричный хэш.
    """
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_manifest() -> dict[int, dict]:
    """Загружает манифест выбранных рядов, индексируя по id.

    Возвращает:
        Словарь id -> запись манифеста.
    """
    return {sid: ucr_manifest_entry(sid) for sid in UCR_FILES}


def load_ucr_series(
    path: Path | None = None, uid: int | None = None
) -> UCRSeries:
    """Читает txt UCR, строит метки и проверяет sha256 по манифесту.

    Параметры:
        path: путь к txt; если None — ищется по uid в ucr_anomaly/.
        uid: идентификатор ряда (обязателен, если path не задан).
    Возвращает:
        Объект UCRSeries.
    """
    manifest = _load_manifest()
    if path is None:
        if uid is None:
            raise ValueError("Нужен path или uid")
        entry = manifest[uid]
        path = UCR_DATA_DIR / entry["file"]
    else:
        path = Path(path)
        m = _UCR_NAME_RE.match(path.name)
        if not m:
            raise ValueError(f"Неверное имя файла UCR: {path.name}")
        uid = int(m.group(1))
    entry = manifest.get(uid)
    if entry is None:
        raise ValueError(f"Ряд {uid} отсутствует в манифесте")
    raw = path.read_text(encoding="utf-8").split()
    values = np.asarray(raw, dtype=np.float64)
    if np.isnan(values).any():
        raise ValueError(f"NaN в ряду {path.name}")
    file_hash = _file_sha256(path)
    expected = entry["sha256"]
    if file_hash != expected:
        raise ValueError(
            f"sha256 не совпал для {path.name}: {file_hash} != {expected}"
        )
    m = _UCR_NAME_RE.match(path.name)
    assert m is not None
    name = m.group(2)
    train_end = int(m.group(3))
    a_start_1 = int(m.group(4))
    a_end_1 = int(m.group(5))
    a_start = a_start_1 - 1
    a_end = a_end_1 - 1
    labels = np.zeros(len(values), dtype=np.int8)
    labels[a_start : a_end + 1] = 1
    assert labels[:train_end].sum() == 0
    assert labels.sum() == a_end - a_start + 1
    assert a_start >= train_end
    return UCRSeries(
        uid=uid,
        name=name,
        values=values,
        labels=labels,
        train_end=train_end,
        anomaly=(a_start, a_end),
        sha256=file_hash,
        path=path,
    )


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


