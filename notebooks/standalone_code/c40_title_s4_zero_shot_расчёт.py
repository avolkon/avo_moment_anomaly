# @title §4: кэш MOMENT-large и метрики zero-shot на ряде 198
t_cache = time.perf_counter()
set_context("moment_model_cache_init", 198)
with timed("moment_model_cache_init"):
    model_cache = MomentModelCache(model_size, device)
timing_rows.append(
    {
        "stage": "moment_model_cache_init",
        "seconds": time.perf_counter() - t_cache,
    }
)
t_zs = time.perf_counter()
set_context("moment_zs_main", 198)
with timed("moment_reset_zero_shot"):
    model_zs = model_cache.reset_zero_shot()
m_zs = _moment_metrics(
    model_zs,
    ctx_198["values"],
    ctx_198["labels"],
    ctx_198["splits"],
    ctx_198["series"].anomaly,
    batch_inf,
    device,
    dry_run,
    "MOMENT_large_zero_shot",
)
metrics_main_rows[:] = [
    x
    for x in metrics_main_rows
    if not str(x.get("method", "")).startswith("MOMENT")
]
metrics_main_rows.append(m_zs)
NOTEBOOK_ARTIFACTS["metrics_main"] = pd.DataFrame(metrics_main_rows)
timing_rows.append(
    {"stage": "moment_zs_main", "seconds": time.perf_counter() - t_zs}
)
