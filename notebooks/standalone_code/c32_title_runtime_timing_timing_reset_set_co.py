# @title runtime: timing — timing_reset_set_context_timed_flush_app
def reset(clear: bool=True) -> None:
    """Сбрасывает накопленные строки (в начале прогона)."""
    global _rows
    if clear:
        _rows = []

def set_context(stage: str, series_id: int | str | None=None) -> None:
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
        _rows.append({'stage': _stage, 'series_id': _series_id, 'operation': operation, 'seconds': time.perf_counter() - t0, **{k: v for k, v in extra.items() if v is not None}})

def flush_append(path=None) -> None:
    """Дописывает накопленные строки в full_run_timing_ops.csv."""
    if not _rows:
        return
    path = path or DATA_DIR / 'full_run_timing_ops.csv'
    df_new = pd.DataFrame(_rows)
    if path.exists():
        df_old = pd.read_csv(path)
        df = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df = df_new

def dataframe() -> pd.DataFrame:
    """Текущие строки как DataFrame."""
    return pd.DataFrame(_rows)
