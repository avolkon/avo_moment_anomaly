# @title §2: кэш MOMENT-large и загрузка весов
class MomentModelCache:
    """Две модели (ZS/FT) один раз; сброс весов через state_dict."""

    def __init__(self, model_size: str = "large", device: str | None = None):
        """Загружает пары ZS/FT и сохраняет снимок предобученных весов."""
        self.model_size = model_size
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model_zs = load_moment_model(
            model_size, finetune=False, device=self.device
        )
        self.model_ft = load_moment_model(
            model_size, finetune=True, device=self.device
        )
        self._pretrained_state = {
            k: v.detach().cpu().clone()
            for k, v in self.model_zs.state_dict().items()
        }

    def reset_zero_shot(self):
        """Сбрасывает ZS-модель к предобученным весам."""
        self.model_zs.load_state_dict(self._pretrained_state)
        self.model_zs.eval()
        return self.model_zs

    def reset_for_finetune(self):
        """Сбрасывает FT-модель к предобученным весам перед головой."""
        self.model_ft.load_state_dict(self._pretrained_state)
        self.model_ft.train()
        return self.model_ft


def resolve_model_id(model_size: str) -> str:
    """Возвращает HuggingFace id по размеру модели.

    Параметры:
        model_size: "large" или "small".
    Возвращает:
        Идентификатор модели.
    """
    if model_size == "small":
        return MOMENT_MODEL_SMALL
    return MOMENT_MODEL_LARGE


def load_moment_model(
    model_size: str = "large",
    finetune: bool = False,
    device: str | None = None,
):
    """Загружает MOMENTPipeline в режиме reconstruction.

    Параметры:
        model_size: large или small.
        finetune: если True — заморозка encoder/embedder, голова обучаема.
        device: cuda или cpu.
    Возвращает:
        Модель torch.
    """
    model_id = resolve_model_id(model_size)
    kwargs: dict[str, Any] = {"task_name": "reconstruction"}
    if finetune:
        kwargs.update(
            {
                "freeze_embedder": True,
                "freeze_encoder": True,
                "freeze_head": False,
                "enable_gradient_checkpointing": False,
            }
        )
    model = MOMENTPipeline.from_pretrained(model_id, model_kwargs=kwargs)
    model.init()
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).float()
    if not finetune:
        model.eval()
    return model


@torch.no_grad()
def reconstruct_part(
    model,
    dataset: WindowDataset,
    batch_size: int = 32,
    mask_mode: str = "none",
    device: str | None = None,
) -> np.ndarray:
    """Реконструирует часть ряда и возвращает 1d массив длины части.

    Параметры:
        model: MOMENT в eval().
        dataset: WindowDataset части.
        batch_size: размер батча.
        mask_mode: "none" или "interleaved4" (не в минимальном пути).
        device: устройство.
    Возвращает:
        Реконструкция части ряда.
    """
    if mask_mode != "none":
        raise NotImplementedError("interleaved4 вынесен в extended pipeline")
    model.eval()
    if device is None:
        device = next(model.parameters()).device.type
        if device == "cuda":
            device = "cuda"
        else:
            device = "cpu"
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    recon_windows: List[np.ndarray] = []
    with timed(
        "moment_infer_batches", n_windows=len(dataset), batch_size=batch_size
    ):
        for batch in loader:
            if len(batch) == 4:
                x, input_mask, _, _ = batch
            else:
                x, input_mask = (batch[0], batch[1])
            x = x.to(device).float()
            input_mask = input_mask.to(device)
            out = model(x_enc=x, input_mask=input_mask)
            rec = out.reconstruction.detach().cpu().numpy()
            for i in range(rec.shape[0]):
                recon_windows.append(rec[i, 0, :])
    length = dataset.length_part
    with timed(
        "moment_stitch_windows",
        n_windows=len(recon_windows),
        length_part=length,
    ):
        windows_arr = np.stack(recon_windows, axis=0)
        return stitch_window_predictions(
            windows_arr, length, seq_len=dataset.seq_len
        )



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
