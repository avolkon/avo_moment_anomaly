# @title §2: контрольная точка MOMENT и файл .out (продолжение)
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
