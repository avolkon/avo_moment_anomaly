# @title §2: индексы окон и датасет WindowDataset (продолжение)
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
    for i, start in enumerate(starts):
        s = int(start)
        e = min(s + seq_len, length)
        seg_len = e - s
        acc[s:e] += per_window[i, :seg_len][-seg_len:]
        cnt[s:e] += 1.0
    assert np.all(cnt > 0), "Не все точки части покрыты окнами"
    return (acc / cnt).astype(np.float64)
