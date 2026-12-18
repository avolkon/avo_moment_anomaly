"""Нарезка окон длины 512 и склейка пошаговых score."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from src.config import SEQ_LEN


def window_starts(
    length: int,
    stride: int,
    seq_len: int = SEQ_LEN,
) -> np.ndarray:
    """Возвращает индексы начала окон с выравниванием последнего окна по концу.

    Параметры:
        length: длина части ряда.
        stride: шаг между окнами.
        seq_len: длина окна.
    Возвращает:
        Массив стартовых индексов окон.
    """
    if length <= 0:
        return np.array([], dtype=np.int64)
    if length <= seq_len:
        return np.array([0], dtype=np.int64)

    # Регулярная сетка стартов с шагом stride внутри [0, length - seq_len].
    starts = list(range(0, length - seq_len + 1, stride))
    last_start = length - seq_len
    # Хвост: последнее окно выравниваем по концу части, иначе конец не покрыт.
    if not starts or starts[-1] != last_start:
        starts.append(last_start)
    return np.asarray(starts, dtype=np.int64)


class WindowDataset(Dataset):
    """Нарезает часть ряда на окна совместимые с MOMENT.

    __getitem__: x [1, 512], input_mask [512], labels [1, 512], start.
    """

    def __init__(
        self,
        values: np.ndarray,
        labels: np.ndarray,
        part_slice: slice,
        stride: int,
        seq_len: int = SEQ_LEN,
    ):
        """Инициализирует датасет окон для среза ряда.

        Параметры:
            values: полный стандартизованный ряд.
            labels: метки 0/1 той же длины.
            part_slice: срез fit, val или test.
            stride: шаг нарезки.
            seq_len: длина окна.
        """
        self.seq_len = seq_len
        self.part_start = part_slice.start or 0
        # Локальная копия части ряда и меток без утечки из других сплитов.
        part = values[part_slice]
        part_labels = labels[part_slice]
        self.length_part = len(part)
        self.starts = window_starts(self.length_part, stride, seq_len)
        self._values = part
        self._labels = part_labels

    def __len__(self) -> int:
        """Число окон в датасете."""
        return len(self.starts)

    def __getitem__(
        self,
        idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Возвращает одно окно и индекс начала в локальных координатах части.

        Параметры:
            idx: индекс окна.
        Возвращает:
            x, input_mask, labels, start (глоб. индекс начала окна).
        """
        start_local = int(self.starts[idx])
        end_local = start_local + self.seq_len
        # Срез значений и меток в локальных координатах part_slice.
        seg = self._values[start_local:end_local]
        seg_lab = self._labels[start_local:end_local]

        # Padding слева: короткий хвост; mask=0 на pad.
        if len(seg) < self.seq_len:
            pad = self.seq_len - len(seg)
            seg = np.pad(seg, (pad, 0), mode="constant")
            seg_lab = np.pad(seg_lab, (pad, 0), mode="constant")
            mask = np.zeros(self.seq_len, dtype=np.float32)
            mask[pad:] = 1.0
        else:
            mask = np.ones(self.seq_len, dtype=np.float32)

        x = torch.tensor(seg, dtype=torch.float32).unsqueeze(0)
        lab = torch.tensor(seg_lab, dtype=torch.int64).unsqueeze(0)
        input_mask = torch.tensor(mask, dtype=torch.float32)
        # global_start — для отладки и привязки к полному ряду.
        global_start = self.part_start + max(0, start_local)
        return x, input_mask, lab, global_start


def stitch_window_predictions(
    windows: np.ndarray,
    length: int,
    seq_len: int = SEQ_LEN,
) -> np.ndarray:
    """Склеивает предсказания окон при stride=seq_len.

    Берёт первые length//seq_len блоков по seq_len и хвост n_unique
    из последнего окна (перекрытия не усредняются).

    Параметры:
        windows: массив [N, seq_len] в порядке индексов датасета.
        length: длина части ряда (число точек).
        seq_len: длина окна.
    Возвращает:
        Ряд длины length.
    """
    if windows.size == 0:
        return np.zeros(length, dtype=np.float64)
    # Разворачиваем N×seq_len в линейный буфер для префикса и хвоста.
    flat = np.asarray(windows, dtype=np.float64).reshape(-1)
    # Хвост n_unique из конца последнего окна (stride=seq_len).
    n_unique = seq_len - flat.shape[0] + length
    prefix_len = seq_len * (length // seq_len)
    # Короткая часть: всё берём из начала flat без хвостового окна.
    if prefix_len >= length or n_unique <= 0:
        out = flat[:length]
    elif n_unique > seq_len:
        raise ValueError(
            f"Некорректная склейка: length={length}, N={len(windows)}, "
            f"n_unique={n_unique}"
        )
    else:
        # Длинная часть: блоки stride=seq_len + уникальный хвост.
        parts = []
        if prefix_len > 0:
            parts.append(flat[:prefix_len])
        parts.append(flat[-n_unique:])
        out = np.concatenate(parts)
    if out.shape[0] != length:
        raise ValueError(f"Длина после склейки {out.shape[0]} != {length}")
    return out


def stitch_scores(
    per_window: np.ndarray,
    starts: np.ndarray,
    length: int,
    part_offset: int = 0,
) -> np.ndarray:
    """Склеивает score окон в массив длины length усреднением перекрытий.

    Параметры:
        per_window: массив формы [N, seq_len] со score в каждом окне.
        starts: локальные старты окон (как в WindowDataset.starts).
        length: длина части ряда.
        part_offset: смещение part_slice.start для глобальных индексов.
    Возвращает:
        Массив score длины length.
    """
    acc = np.zeros(length, dtype=np.float64)
    cnt = np.zeros(length, dtype=np.float64)
    seq_len = per_window.shape[1]

    # Накопление score по окнам; в перекрытиях делим acc на cnt.
    for i, start in enumerate(starts):
        s = int(start)
        e = min(s + seq_len, length)
        seg_len = e - s
        acc[s:e] += per_window[i, :seg_len][-seg_len:]
        cnt[s:e] += 1.0

    assert np.all(cnt > 0), "Не все точки части покрыты окнами"
    return (acc / cnt).astype(np.float64)


def stitch_scores_fixed(
    per_window: List[np.ndarray],
    dataset: WindowDataset,
    length: int,
) -> np.ndarray:
    """Склеивает score окон; упрощённая версия для списка окон по датасету.

    Параметры:
        per_window: список массивов длины seq_len.
        dataset: WindowDataset с starts.
        length: длина части.
    Возвращает:
        Склеенный 1d score.
    """
    acc = np.zeros(length, dtype=np.float64)
    cnt = np.zeros(length, dtype=np.float64)
    seq_len = dataset.seq_len

    # Список score по окнам: усреднение перекрытий как в stitch_scores.
    for scores, start_local in zip(per_window, dataset.starts):
        s = int(start_local)
        valid_len = min(seq_len, length - s)
        seg = scores[-valid_len:] if len(scores) >= valid_len else scores
        acc[s : s + valid_len] += seg[:valid_len]
        cnt[s : s + valid_len] += 1.0

    assert np.all(cnt > 0)
    return (acc / cnt).astype(np.float64)


def test_window_owner_indices(
    dataset: WindowDataset,
    length: int,
) -> np.ndarray:
    """Для бутстрэпа: индекс окна-«владельца» для каждой точки части.

    Первое окно, покрывающее точку t, владеет t; хвостовое окно — остатком.

    Параметры:
        dataset: датасет тестовых окон.
        length: длина тестовой части.
    Возвращает:
        Массив длины length с индексами окон.
    """
    owners = np.full(length, -1, dtype=np.int64)
    seq_len = dataset.seq_len
    # Первое окно, покрывающее t, — владелец для bootstrap по окнам.
    for win_idx, start in enumerate(dataset.starts):
        s = int(start)
        e = min(s + seq_len, length)
        for t in range(s, e):
            if owners[t] < 0:
                owners[t] = win_idx
    assert np.all(owners >= 0)
    return owners
