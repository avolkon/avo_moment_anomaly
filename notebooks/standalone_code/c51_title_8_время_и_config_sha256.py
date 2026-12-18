# @title §8: время и config_sha256
nb_stage8_finalize()
print(json.dumps(NOTEBOOK_ARTIFACTS['run_budget_summary'], indent=2))
sha_end = NOTEBOOK_ARTIFACTS["run_manifest"]["config_sha256"]
print("config_sha256 (конец):", sha_end)
