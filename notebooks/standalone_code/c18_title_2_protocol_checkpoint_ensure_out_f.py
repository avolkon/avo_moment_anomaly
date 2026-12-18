# @title §2: контрольная точка MOMENT и файл .out
def ensure_out_file() -> Path:
    """Возвращает .out туториала при отсутствии валидного sha256."""
    if OUT_PATH.is_file():
        digest = hashlib.sha256(OUT_PATH.read_bytes()).hexdigest()
        if digest == OUT_FILE_SHA256:
            return OUT_PATH
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(OUT_URL, OUT_PATH)
    digest = hashlib.sha256(OUT_PATH.read_bytes()).hexdigest()
    if digest != OUT_FILE_SHA256:
        raise ValueError(
            f"sha256 .out: ожидалось {OUT_FILE_SHA256}, получено {digest}",
        )
    return OUT_PATH


def load_moment_out_raw(
    header: Union[Literal["none"], int] = "none",
) -> tuple[np.ndarray, np.ndarray]:
    """Читает .out: значения и метки как в файле (без масштабирования)."""
    ensure_out_file()
    if header == "none":
        df = pd.read_csv(OUT_PATH, header=None)
    else:
        df = pd.read_csv(OUT_PATH, header=0)
    series_col = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    series_col.interpolate(method="cubic", inplace=True)
    raw = series_col.values.astype(np.float64)
    labels = df.iloc[:, -1].fillna(0).values.astype(np.int64)
    return (raw, labels)


def scale_series_moment(
    raw: np.ndarray, train_end: int = TRAIN_END_MOMENT
) -> np.ndarray:
    """StandardScaler на префиксе train_end, как в туториале MOMENT."""
    scaler = StandardScaler()
    scaler.fit(raw[:train_end].reshape(-1, 1))
    return scaler.transform(raw.reshape(-1, 1)).ravel()


def anomaly_span_from_labels(labels: np.ndarray) -> tuple[int, int]:
    """Индексы начала и конца аномалии по меткам (0-based включительно)."""
    idx = np.where(labels > 0)[0]
    if len(idx) == 0:
        return (-1, -1)
    return (int(idx[0]), int(idx[-1]))


def _zs_test_metrics(
    scaled: np.ndarray,
    labels: np.ndarray,
    val_slice: slice,
    test_slice: slice,
    anomaly_global: tuple[int, int],
    model,
    device: str,
    batch_size: int,
) -> dict:
    """Метрики ZS на test с τ по val (max)."""
    val_recon = reconstruct_part(
        model,
        WindowDataset(scaled, labels, val_slice, STRIDE_EVAL),
        batch_size=batch_size,
        device=device,
    )
    val_scores = score_from_recon(scaled[val_slice], val_recon, "se")
    tau = threshold_from_val(val_scores, "max")
    test_recon = reconstruct_part(
        model,
        WindowDataset(scaled, labels, test_slice, STRIDE_EVAL),
        batch_size=batch_size,
        device=device,
    )
    test_scores = score_from_recon(scaled[test_slice], test_recon, "se")
    return evaluate_scores(
        labels[test_slice],
        test_scores,
        tau,
        anomaly_global=anomaly_global,
        test_start=test_slice.start,
    )


def pipeline_zero_shot_adj_best_f1(
    values: np.ndarray,
    labels: np.ndarray,
    test_slice: slice,
    model,
    device: str,
    batch_size: int = 32,
) -> float:
    """Наш pipeline: WindowDataset, склейка окон, SE, adjbestf1 на test."""
    test_ds = WindowDataset(values, labels, test_slice, STRIDE_EVAL)
    recon = reconstruct_part(
        model, test_ds, batch_size=batch_size, device=device
    )
    test_x = values[test_slice]
    scores = score_from_recon(test_x, recon, kind="se")
    return float(adjbestf1(labels[test_slice], scores))


def assert_out_txt_values_identical(tol: float = 0.0) -> float:
    """Жёсткая проверка: .out (header=None) и UCR txt — те же значения."""
    raw_out, _ = load_moment_out_raw(header="none")
    txt = load_ucr_series(uid=198)
    diff = float(np.max(np.abs(raw_out - txt.values)))
    if diff > tol:
        raise RuntimeError(
            f".out (header=None) и txt расходятся: max|diff|={diff}, "
            f"ожидалось ≤ {tol}"
        )
    return diff


