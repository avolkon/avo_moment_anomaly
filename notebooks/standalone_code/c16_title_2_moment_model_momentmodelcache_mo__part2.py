# @title §2: кэш MOMENT-large и загрузка весов (продолжение)
def moment_scores_for_splits(
    model,
    values: np.ndarray,
    labels: np.ndarray,
    splits: dict,
    stride_fit: int,
    stride_eval: int,
    batch_size: int = 32,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Считает score MOMENT на val и test и замеряет время инференса test.

    Параметры:
        model: MOMENT eval.
        values: стандартизованный ряд.
        labels: метки.
        splits: fit, val, test.
        stride_fit: шаг окон fit.
        stride_eval: шаг val/test.
        batch_size: батч инференса.
        device: устройство.
    Возвращает:
        (val_scores, test_scores, runtime_test_s).
    """
    val_ds = WindowDataset(values, labels, splits["val"], stride_eval)
    test_ds = WindowDataset(values, labels, splits["test"], stride_eval)
    t0 = time.perf_counter()
    val_recon = reconstruct_part(
        model, val_ds, batch_size=batch_size, device=device
    )
    test_recon = reconstruct_part(
        model, test_ds, batch_size=batch_size, device=device
    )
    runtime = time.perf_counter() - t0
    val_x = values[splits["val"]]
    test_x = values[splits["test"]]
    val_scores = score_from_recon(val_x, val_recon)
    test_scores = score_from_recon(test_x, test_recon)
    return (val_scores, test_scores, runtime)


@dataclass
class FTConfig:
    """Параметры linear probing головы MOMENT."""

    lr: float = 0.0001
    batch_size: int = 16
    max_epochs: int = 15
    patience: int = 3
    mask_ratio: float = 0.3
    grad_clip: float = 1.0
    seed: int = SEED


@dataclass
class FTResult:
    """Результат обучения головы."""

    best_epoch: int
    best_val_mse: float
    history: List[dict] = field(default_factory=list)
    checkpoint_path: Optional[Path] = None
