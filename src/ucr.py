"""Загрузка рядов UCR Anomaly Archive и разбиение fit/val/test."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.config import (
    MAIN_FIT_END,
    MAIN_VAL_END,
    MANIFEST_PATH,
    UCR_DIR,
    VAL_FRAC_MAIN,
)

_UCR_NAME_RE = re.compile(r"^(\d+)_UCR_Anomaly_(.+?)_(\d+)_(\d+)_(\d+)\.txt$")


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
    # JSON: список рядов панели и основного 198 с sha256 файлов.
    with open(MANIFEST_PATH, encoding="utf-8") as fh:
        rows = json.load(fh)
    return {int(r["id"]): r for r in rows}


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
        # Путь к txt из манифеста (фиксированный набор рядов).
        entry = manifest[uid]
        path = UCR_DIR / entry["file"]
    else:
        path = Path(path)
        m = _UCR_NAME_RE.match(path.name)
        if not m:
            raise ValueError(f"Неверное имя файла UCR: {path.name}")
        uid = int(m.group(1))

    entry = manifest.get(uid)
    if entry is None:
        raise ValueError(f"Ряд {uid} отсутствует в манифесте")

    # Чтение: один столбец, возможно в одну строку.
    raw = path.read_text(encoding="utf-8").split()
    values = np.asarray(raw, dtype=np.float64)
    if np.isnan(values).any():
        raise ValueError(f"NaN в ряду {path.name}")

    # Контроль целостности данных по манифесту sha256.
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

    # Индексы в имени файла — 1-based; массив — 0-based.
    a_start = a_start_1 - 1
    a_end = a_end_1 - 1
    labels = np.zeros(len(values), dtype=np.int8)
    labels[a_start : a_end + 1] = 1

    # Инварианты UCR: аномалия только в test, длина совпадает с именем.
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
    # Для 198 — фиксированные границы; иначе val в хвосте train.
    length = len(series.values)
    train_end = series.train_end

    if main_series and series.uid == 198:
        # Техдизайн сдачи: 0–40k fit, 40–50k val, далее test.
        fit = slice(0, MAIN_FIT_END)
        val = slice(MAIN_FIT_END, MAIN_VAL_END)
        test = slice(MAIN_VAL_END, length)
    else:
        # Панель: val — хвост train-префикса без утечки в test.
        val_len = int(train_end * val_frac)
        val_len = max(1, val_len)
        fit_end = train_end - val_len
        fit = slice(0, fit_end)
        val = slice(fit_end, train_end)
        test = slice(train_end, length)

    a0, a1 = series.anomaly
    # Аномалия целиком лежит в test (нет утечки в fit/val).
    assert a0 >= test.start and a1 < test.stop
    assert series.labels[fit].sum() == 0
    assert series.labels[val].sum() == 0

    return {"fit": fit, "val": val, "test": test}
