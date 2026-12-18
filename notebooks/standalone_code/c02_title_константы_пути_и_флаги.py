# @title Константы: пути и флаги
NOTEBOOK_ROOT = Path.cwd()
DATA_DIR = (NOTEBOOK_ROOT / "data_ucr").resolve()
UCR_DATA_DIR = DATA_DIR / "ucr_anomaly"
UCR_DIR = UCR_DATA_DIR
_out_name = "198_UCR_Anomaly_tiltAPB2_50000_124159_124985.out"
MOMENT_OUT_PATH = DATA_DIR / "moment_tutorial" / _out_name
CHECKPOINT_DIR = DATA_DIR / "checkpoints"
_env_dry = os.environ.get("STANDALONE_DRY_RUN")
if _env_dry is None:
    DRY_RUN = False
else:
    DRY_RUN = _env_dry.strip().lower() not in ("0", "false", "no")
FORCE_MANUAL_DATA = os.environ.get(
    "STANDALONE_FORCE_MANUAL", "0",
).strip().lower() in ("1", "true", "yes")

pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False