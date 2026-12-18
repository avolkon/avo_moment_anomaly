# @title run: состояние и этапы §3–§4
@dataclass
class NotebookRun:
    """Состояние полного прогона между ячейками разделов."""

    config: dict[str, Any]
    dry_run: bool = False
    device: str = "cpu"
    model_size: str = "large"
    max_epochs_main: int = 15
    max_epochs_panel: int = 10
    panel_ids: list[int] = field(default_factory=list)
    batch_inf: int = 32
    batch_ft: int = 16
    timing_rows: list[dict[str, Any]] = field(default_factory=list)
    metrics_main_rows: list[dict[str, Any]] = field(default_factory=list)
    panel_rows: list[dict[str, Any]] = field(default_factory=list)
    cache: Any = None
    ctx: Optional[dict] = None
    bb: Optional[str] = None
    model_zs: Any = None
    model_ft: Any = None
    run_start_perf: float = 0.0
    run_start_utc: str = ""
    sig_rows: list[dict] = field(default_factory=list)


def _put_frame(name: str, df: pd.DataFrame) -> None:
    """Сохраняет копию DataFrame в NOTEBOOK_ARTIFACTS."""
    NOTEBOOK_ARTIFACTS[name] = df.copy()


def _put_dict(name: str, data: dict) -> None:
    """Сохраняет словарь в NOTEBOOK_ARTIFACTS."""
    NOTEBOOK_ARTIFACTS[name] = data


class LimitedWindowDataset(WindowDataset):
    """Ограничение числа окон для dry-run."""

    def __init__(self, *args, max_windows: int | None = None, **kwargs):
        """Опционально обрезает список окон до max_windows."""
        super().__init__(*args, **kwargs)
        if max_windows is not None and len(self.starts) > max_windows:
            self.starts = self.starts[:max_windows]

    def __len__(self) -> int:
        """Число окон после возможного обрезания."""
        return len(self.starts)


def _ds(values, labels, sl, stride, dry_run: bool, limit_train: bool = False):
    """WindowDataset с укорочением окон в dry-run."""
    if dry_run and limit_train:
        start = sl.start or 0
        end = min(sl.stop, start + 1024)
        sl = slice(start, end)
    mw = 2 if dry_run and limit_train else None
    return LimitedWindowDataset(values, labels, sl, stride, max_windows=mw)


def _moment_metrics(
    model,
    values,
    labels,
    splits,
    anomaly,
    batch_size,
    device,
    dry_run,
    method_name,
):
    """Метрики MOMENT на test с порогом max по val."""
    if dry_run:
        rng = np.random.default_rng(abs(method_name.__hash__()) % 2**31)
        val_scores = rng.random(splits["val"].stop - splits["val"].start)
        test_scores = rng.random(splits["test"].stop - splits["test"].start)
        runtime = 0.01
    else:
        val_scores, test_scores, runtime = moment_scores_for_splits(
            model,
            values,
            labels,
            splits,
            STRIDE_FIT,
            STRIDE_EVAL,
            batch_size=batch_size,
            device=device,
        )
    tau = threshold_from_val(val_scores, "max")
    m = evaluate_scores(
        labels[splits["test"]],
        test_scores,
        tau,
        anomaly_global=anomaly,
        test_start=splits["test"].start,
    )
    m["method"] = method_name
    m["runtime_s"] = runtime
    return m


def nb_run_configure(config: dict, dry_run: bool) -> NotebookRun:
    """Инициализирует прогон: устройство, эпохи, панель (как pipeline_full)."""
    global NB_RUN
    NOTEBOOK_ARTIFACTS.clear()
    control_randomness(int(config["seed"]))
    reset(clear=True)
    model_size = config.get("MODEL_SIZE", config.get("model_size", "large"))
    if dry_run or not __import__("torch").cuda.is_available():
        model_size = "small"
    device = (
        "cuda"
        if __import__("torch").cuda.is_available() and (not dry_run)
        else "cpu"
    )
    panel_ids = list(config.get("panel_series_ids", PANEL_SERIES_IDS))
    if dry_run:
        panel_ids = panel_ids[:2]
    NB_RUN = NotebookRun(
        config=config,
        dry_run=dry_run,
        device=device,
        model_size=model_size,
        max_epochs_main=(
            1 if dry_run else int(config.get("MAX_EPOCHS_MAIN", 15))
        ),
        max_epochs_panel=(
            1 if dry_run else int(config.get("MAX_EPOCHS_PANEL", 10))
        ),
        panel_ids=panel_ids,
        batch_inf=int(config.get("inference_batch_size", 32)),
        batch_ft=int(config.get("finetune_batch_size", 16)),
        run_start_perf=time.perf_counter(),
        run_start_utc=datetime.now(timezone.utc).isoformat(),
    )
    ctx = prepare_series_context(198, main_series=True)
    NB_RUN.ctx = ctx
    set_context("full_run", "")
    return NB_RUN


def nb_stage3_baselines() -> None:
    """§3: выбор BB и метрики B0–B2 на test 198."""
    r = NB_RUN
    assert r and r.ctx
    values = r.ctx["values"]
    labels = r.ctx["labels"]
    splits = r.ctx["splits"]
    series = r.ctx["series"]
    t0 = time.perf_counter()
    set_context("baselines_main", 198)
    with timed("select_best_baseline"):
        bb_auto, _ = bb_selection_val_rows(
            values, splits["val"], splits["fit"], seed=int(r.config["seed"])
        )
        r.bb = r.config.get("best_baseline") or bb_auto
        _, bb_rows = bb_selection_val_rows(
            values, splits["val"], splits["fit"], seed=int(r.config["seed"])
        )
        _put_frame("bb_selection_val", pd.DataFrame(bb_rows))
    r.metrics_main_rows = []
    for method in ["B0_zscore", "B1_moving_average", "B2_isolation_forest"]:
        with timed("baseline_evaluate_test", method=method):
            m = evaluate_baseline_on_test(
                method, values, labels, splits, series.anomaly, "max"
            )
        m["runtime_s"] = 0.0
        m["is_bb"] = int(method == r.bb)
        r.metrics_main_rows.append(m)
    _put_frame("metrics_main", pd.DataFrame(r.metrics_main_rows))
    r.timing_rows.append(
        {"stage": "baselines_main", "seconds": time.perf_counter() - t0}
    )


def nb_stage4_moment_zs() -> None:
    """§4: кэш MOMENT и zero-shot метрики на 198."""
    r = NB_RUN
    assert r and r.ctx
    values = r.ctx["values"]
    labels = r.ctx["labels"]
    splits = r.ctx["splits"]
    series = r.ctx["series"]
    if r.cache is None:
        t0 = time.perf_counter()
        set_context("moment_model_cache_init", 198)
        with timed("moment_model_cache_init"):
            r.cache = MomentModelCache(r.model_size, r.device)
        r.timing_rows.append(
            {
                "stage": "moment_model_cache_init",
                "seconds": time.perf_counter() - t0,
            }
        )
    t0 = time.perf_counter()
    set_context("moment_zs_main", 198)
    with timed("moment_reset_zero_shot"):
        r.model_zs = r.cache.reset_zero_shot()
    m_zs = _moment_metrics(
        r.model_zs,
        values,
        labels,
        splits,
        series.anomaly,
        r.batch_inf,
        r.device,
        r.dry_run,
        "MOMENT_large_zero_shot",
    )
    rows = list(r.metrics_main_rows) if r.metrics_main_rows else []
    rows = [
        x for x in rows if not str(x.get("method", "")).startswith("MOMENT")
    ]
    rows.append(m_zs)
    r.metrics_main_rows = rows
    _put_frame("metrics_main", pd.DataFrame(r.metrics_main_rows))
    r.timing_rows.append(
        {"stage": "moment_zs_main", "seconds": time.perf_counter() - t0}
    )
