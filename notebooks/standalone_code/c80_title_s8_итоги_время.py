# @title §8: время прогона и сверка хеша конфигурации
actual = time.perf_counter() - run_start_perf
NOTEBOOK_ARTIFACTS["full_run_timing"] = pd.DataFrame(timing_rows)
NOTEBOOK_ARTIFACTS["run_budget_summary"] = {
    "actual_seconds": actual,
    "actual_minutes": actual / 60.0,
    "run_start_utc": run_start_utc,
    "run_end_utc": datetime.now(timezone.utc).isoformat(),
    "dry_run": dry_run,
}
sha_end = verify_config_sha256(CONFIG)
print(
    f"Время прогона: {actual:.2f} с ({actual / 60.0:.2f} мин); "
    f"dry_run={dry_run}",
)
print("config_sha256 (конец):", sha_end)
