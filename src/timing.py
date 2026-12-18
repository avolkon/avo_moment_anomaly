"""Детальный учёт времени операций pipeline."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Iterator

import pandas as pd

from src.config import RESULTS_DIR

# Глобальный буфер _rows — один CSV на прогон; flush в конце стадий.
# series_id в строке связывает узкие места с конкретным рядом панели.
# perf_counter — монотонные секунды; не смешиваем с wall-clock логами.

_rows: list[dict[str, Any]] = []
_stage: str = ""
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
        # Одна строка на операцию: stage/series_id задаются через set_context.
        _rows.append(
            {
                "stage": _stage,
                "series_id": _series_id,
                "operation": operation,
                "seconds": time.perf_counter() - t0,
                **{k: v for k, v in extra.items() if v is not None},
            }
        )


def flush_append(path=None) -> None:
    """Дописывает накопленные строки в full_run_timing_ops.csv."""
    if not _rows:
        return
    path = path or RESULTS_DIR / "full_run_timing_ops.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df_new = pd.DataFrame(_rows)
    # Дозапись через concat — несколько стадий пишут в один timing без потерь.
    if path.exists():
        df_old = pd.read_csv(path)
        df = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df = df_new
    df.to_csv(path, index=False)


def dataframe() -> pd.DataFrame:
    """Текущие строки как DataFrame."""
    return pd.DataFrame(_rows)
