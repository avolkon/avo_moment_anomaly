# @title §8: время прогона и сверка хеша конфигурации
flush_append()
actual = time.perf_counter() - run_start_perf
NOTEBOOK_ARTIFACTS['full_run_timing'] = pd.DataFrame(timing_rows)
NOTEBOOK_ARTIFACTS['run_budget_summary'] = {
    'actual_seconds': actual,
    'actual_minutes': actual / 60.0,
    'run_start_utc': run_start_utc,
    'run_end_utc': datetime.now(timezone.utc).isoformat(),
    'dry_run': dry_run,
}
NOTEBOOK_ARTIFACTS['run_manifest'] = {
    'config_sha256': verify_config_sha256(CONFIG),
    'actual_seconds': actual,
    'dry_run': dry_run,
}
from pprint import pformat
print(pformat(NOTEBOOK_ARTIFACTS['run_budget_summary']))
print('config_sha256 (конец):', NOTEBOOK_ARTIFACTS['run_manifest']['config_sha256'])
