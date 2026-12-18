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



def run_protocol_checkpoints(
    model_size: str = "large",
    device: str | None = None,
    batch_size: int = 32,
    seed: int = 42,
    dry_run: bool = False,
) -> pd.DataFrame:
    """Таблица protocol_checkpoint.csv; стоп при расхождении out/txt."""
    if dry_run:
        df = pd.DataFrame([{"row_id": "dry_run", "source": "skipped"}])
        return df
    control_randomness(seed)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    max_diff = assert_out_txt_values_identical(tol=0.0)
    model = load_moment_model(model_size, finetune=False, device=device)
    ctx = prepare_series_context(198, main_series=True)
    val_sl = ctx["splits"]["val"]
    rows: list[dict] = [
        {
            "row_id": "a_published",
            "source": "tutorial_anomaly_detection.ipynb",
            "adj_best_f1": PUBLISHED_ADJ_BEST_F1,
            "auc_pr": np.nan,
            "auc_roc": np.nan,
            "n_points": 128767,
            "n_anomaly": 826,
            "anomaly_start": 124159,
            "anomaly_end": 124984,
            "train_end": TRAIN_END_MOMENT,
            "detail": f"citation={TUTORIAL_CITATION}",
            "max_abs_diff_out_txt": np.nan,
        }
    ]
    for row_id, header in (
        ("b_out_header0", 0),
        ("c_out_header_none", "none"),
    ):
        raw, labels = load_moment_out_raw(header=header)
        scaled = scale_series_moment(raw)
        test_sl = slice(TRAIN_END_MOMENT, len(scaled))
        a0, a1 = anomaly_span_from_labels(labels)
        m = _zs_test_metrics(
            scaled,
            labels,
            val_sl,
            test_sl,
            (a0, a1),
            model,
            device,
            batch_size,
        )
        rows.append(
            {
                "row_id": row_id,
                "source": f"moment_out_header={header}",
                "adj_best_f1": m["adj_best_f1"],
                "auc_pr": m["auc_pr"],
                "auc_roc": m["auc_roc"],
                "n_points": len(raw),
                "n_anomaly": int(labels.sum()),
                "anomaly_start": a0,
                "anomaly_end": a1,
                "train_end": TRAIN_END_MOMENT,
                "detail": "our_pipeline_ZS_large_SE",
                "max_abs_diff_out_txt": (
                    max_diff if row_id == "c_out_header_none" else np.nan
                ),
            }
        )
    series = ctx["series"]
    values, labels, splits = (ctx["values"], ctx["labels"], ctx["splits"])
    test_sl = splits["test"]
    m = _zs_test_metrics(
        values,
        labels,
        splits["val"],
        test_sl,
        series.anomaly,
        model,
        device,
        batch_size,
    )
    a0, a1 = series.anomaly
    rows.append(
        {
            "row_id": "d_ucr_txt_827",
            "source": "ucr_txt_manifest",
            "adj_best_f1": m["adj_best_f1"],
            "auc_pr": m["auc_pr"],
            "auc_roc": m["auc_roc"],
            "n_points": len(series.values),
            "n_anomaly": int(series.labels.sum()),
            "anomaly_start": a0,
            "anomaly_end": a1,
            "train_end": series.train_end,
            "detail": "our_pipeline_ZS_large_SE_split_сдачи",
            "max_abs_diff_out_txt": max_diff,
        }
    )
    df = pd.DataFrame(rows)
    return df
