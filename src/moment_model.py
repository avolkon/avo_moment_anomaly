"""Загрузка MOMENT, инференс и linear probing головы реконструкции."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import (
    CHECKPOINTS_DIR,
    MOMENT_MODEL_LARGE,
    MOMENT_MODEL_SMALL,
    SEED,
)
from src.scores import score_from_recon
from src.timing import timed
from src.windows import WindowDataset, stitch_window_predictions

# Инференс и FT головы — единый контракт с WindowDataset / stitch.


class MomentModelCache:
    """Две модели (ZS/FT) один раз; сброс весов через state_dict."""

    def __init__(self, model_size: str = "large", device: str | None = None):
        """Загружает пары ZS/FT и сохраняет снимок предобученных весов."""
        # Две копии весов: zero-shot и fine-tune без повторного download.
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
        # Восстановление снимка encoder+голова до любых FT-попыток.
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
    from momentfm import MOMENTPipeline

    # from_pretrained с заморозкой тела при finetune
    model_id = resolve_model_id(model_size)
    kwargs: dict[str, Any] = {"task_name": "reconstruction"}
    # FT: обучаем только reconstruction-head, тело заморожено.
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
    # float() для согласованности с MSE и батчами DataLoader.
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

    # Прогон батчей и сбор окон реконструкции.
    with timed(
        "moment_infer_batches", n_windows=len(dataset), batch_size=batch_size
    ):
        for batch in loader:
            if len(batch) == 4:
                x, input_mask, _, _ = batch
            else:
                x, input_mask = batch[0], batch[1]
            x = x.to(device).float()
            input_mask = input_mask.to(device)
            # Без маски обучения — чистый forward reconstruction.
            out = model(x_enc=x, input_mask=input_mask)
            rec = out.reconstruction.detach().cpu().numpy()
            # Канал 0 — одномерный ряд в формате MOMENT [B, 1, seq_len].
            for i in range(rec.shape[0]):
                recon_windows.append(rec[i, 0, :])

    length = dataset.length_part
    with timed(
        "moment_stitch_windows",
        n_windows=len(recon_windows),
        length_part=length,
    ):
        # Склейка окон в 1d ряд той же длины, что и part_slice.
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
    # Окна val/test с eval-stride (обычно равен seq_len).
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

    # Score = ошибка реконструкции по точкам (не по окнам).
    val_x = values[splits["val"]]
    test_x = values[splits["test"]]
    val_scores = score_from_recon(val_x, val_recon)
    test_scores = score_from_recon(test_x, test_recon)
    return val_scores, test_scores, runtime


@dataclass
class FTConfig:
    """Параметры linear probing головы MOMENT."""

    lr: float = 1e-4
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


def finetune_head(
    model,
    train_ds: WindowDataset,
    val_ds: WindowDataset,
    values: np.ndarray,
    val_slice: slice,
    cfg: FTConfig,
    checkpoint_name: str = "moment_large_head_best.pt",
    device: str | None = None,
) -> FTResult:
    """Linear probing головы реконструкции с early stopping по val-MSE.

    Параметры:
        model: MOMENT с размороженной головой.
        train_ds: окна fit.
        val_ds: окна val.
        values: стандартизованный ряд (для val-MSE).
        val_slice: срез val в ряду.
        cfg: гиперпараметры.
        checkpoint_name: имя файла чекпоинта.
        device: устройство.
    Возвращает:
        FTResult с историей и путём к лучшим весам.
    """
    from momentfm.utils.masking import Masking

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Режим train: обновляются только requires_grad параметры головы.
    model.train()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Обучаемых параметров: {trainable}")

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=cfg.lr
    )
    # MSE по элементам: маска input_mask задаёт валидные позиции.
    criterion = torch.nn.MSELoss(reduction="none")
    masker = Masking(mask_ratio=cfg.mask_ratio, patch_len=8)
    gen = torch.Generator().manual_seed(cfg.seed)

    # shuffle на fit-окнах; val идёт отдельным reconstruct_part.
    loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=gen,
    )

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CHECKPOINTS_DIR / checkpoint_name
    # Early stopping по val-MSE; лучшие веса — только головы в ckpt_path.
    best_val = float("inf")
    best_epoch = 0
    best_state = None
    patience_left = cfg.patience
    history: List[dict] = []

    # Цикл эпох: masked MSE на fit, val-MSE для early stopping.
    for epoch in range(cfg.max_epochs):
        model.train()
        train_losses = []
        with timed(
            "finetune_train_batch_loop",
            epoch=epoch + 1,
            n_fit_windows=len(train_ds),
        ):
            for x, input_mask, _, _ in loader:
                x = x.to(device).float()
                input_mask = input_mask.to(device)
                # Случайная patch-маска только на обучении (не на val).
                mask = masker.generate_mask(x, input_mask=input_mask)
                optimizer.zero_grad()
                out = model(x_enc=x, input_mask=input_mask, mask=mask)
                rec = out.reconstruction
                per_elem = criterion(rec, x)
                m = input_mask.unsqueeze(1)
                # Среднее MSE только по не-padding позициям маски.
                loss = (per_elem * m).sum() / m.sum().clamp(min=1.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    cfg.grad_clip,
                )
                optimizer.step()
                train_losses.append(float(loss.detach().cpu()))

        # Средний train_loss за эпоху — для лога, не для early stop.
        # Валидация: полная реконструкция val без маски
        model.eval()
        with timed(
            "finetune_val_recon", epoch=epoch + 1, n_val_windows=len(val_ds)
        ):
            with torch.no_grad():
                val_recon = reconstruct_part(
                    model, val_ds, batch_size=cfg.batch_size, device=device
                )
        val_x = values[val_slice]
        val_mse = float(np.mean((val_x - val_recon) ** 2))
        train_mse = float(np.mean(train_losses))
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_mse,
                "val_mse": val_mse,
            }
        )
        print(
            f"Эпоха {epoch + 1}: train_loss={train_mse:.6f} "
            f"val_mse={val_mse:.6f}"
        )

        # Сохранение лучшего чекпоинта и счётчик patience
        if val_mse < best_val - 1e-8:
            # Улучшение val-MSE: сбрасываем patience и пишем чекпоинт.
            best_val = val_mse
            best_epoch = epoch + 1
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            torch.save(best_state, ckpt_path)
            patience_left = cfg.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                # patience исчерпан без улучшения val-MSE.
                print("Early stopping")
                break

    # Загружаем лучшие веса головы перед возвратом в инференс.
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return FTResult(
        best_epoch=best_epoch,
        best_val_mse=best_val,
        history=history,
        checkpoint_path=ckpt_path if best_state else None,
    )
