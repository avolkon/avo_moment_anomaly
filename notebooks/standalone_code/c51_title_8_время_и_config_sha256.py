# @title §8: время и config_sha256
nb_stage8_finalize()
from pprint import pformat

print(pformat(NOTEBOOK_ARTIFACTS["run_budget_summary"]))
sha_end = NOTEBOOK_ARTIFACTS["run_manifest"]["config_sha256"]
print("config_sha256 (конец):", sha_end)
