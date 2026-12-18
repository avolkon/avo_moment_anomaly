# @title §2: дообучение головы реконструкции (API)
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
        checkpoint_name: зарезервировано (веса не пишем на диск).
        device: устройство.
    Возвращает:
        FTResult с историей; лучшие веса уже в model.
    """
    _ = checkpoint_name
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.train()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Обучаемых параметров: {trainable}")
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.lr,
    )
    criterion = torch.nn.MSELoss(reduction="none")
    masker = Masking(mask_ratio=cfg.mask_ratio, patch_len=8)
    gen = torch.Generator().manual_seed(cfg.seed)
    loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=gen,
    )
    best_val = float("inf")
    best_epoch = 0
    best_state = None
    patience_left = cfg.patience
    history: List[dict] = []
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
                mask = masker.generate_mask(x, input_mask=input_mask)
                optimizer.zero_grad()
                out = model(x_enc=x, input_mask=input_mask, mask=mask)
                rec = out.reconstruction
                per_elem = criterion(rec, x)
                m = input_mask.unsqueeze(1)
                loss = (per_elem * m).sum() / m.sum().clamp(min=1.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    cfg.grad_clip,
                )
                optimizer.step()
                train_losses.append(float(loss.detach().cpu()))
        model.eval()
        with timed(
            "finetune_val_recon",
            epoch=epoch + 1,
            n_val_windows=len(val_ds),
        ):
            with torch.no_grad():
                val_recon = reconstruct_part(
                    model,
                    val_ds,
                    batch_size=cfg.batch_size,
                    device=device,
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
            f"val_mse={val_mse:.6f}",
        )
        if val_mse < best_val - 1e-08:
            best_val = val_mse
            best_epoch = epoch + 1
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            patience_left = cfg.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                print("Early stopping")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return FTResult(
        best_epoch=best_epoch,
        best_val_mse=best_val,
        history=history,
        checkpoint_path=None,
    )
