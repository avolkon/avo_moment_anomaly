# @title runtime: timing — reset, context, timed, dataframe
_rows: list = []
_stage: str | None = None
_series_id: int | str | None = None


def reset(clear: bool = True) -> None:
    """Сбрасывает накопленные строки (в начале прогона)."""
    global _rows
    if clear:
        _rows = []


def set_context(stage: str, series_id: int | str | None = None) -> None:
    """Задаёт контекст stage/series_id для следующих timed()."""
    global _stage, _series_id
    _stage = stage
    _series_id = series_id


@contextmanager
def timed(operation: str, **extra: Any) -> Iterator[None]:
    """Контекстный менеджер: пишет одну строку timing при выходе."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        _rows.append(
            {
                "stage": _stage,
                "series_id": _series_id,
                "operation": operation,
                "seconds": time.perf_counter() - t0,
                **{k: v for k, v in extra.items() if v is not None},
            }
        )


def dataframe() -> pd.DataFrame:
    """Текущие строки как DataFrame."""
    return pd.DataFrame(_rows)
