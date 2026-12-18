# @title Константы: пути и флаги
# @title Константы и конфиг
# flake8: noqa: E501
NOTEBOOK_ROOT = Path.cwd()
DATA_DIR = Path(os.environ.get("STANDALONE_DATA_DIR", "./data_ucr")).resolve()
UCR_DATA_DIR = DATA_DIR / "ucr_anomaly"
_out_name = "198_UCR_Anomaly_tiltAPB2_50000_124159_124985.out"
MOMENT_OUT_PATH = DATA_DIR / "moment_tutorial" / _out_name
CHECKPOINT_DIR = DATA_DIR / "checkpoints"
NOTEBOOK_SCRATCH = DATA_DIR / "_scratch"
_dry = os.environ.get("STANDALONE_DRY_RUN", "1")
DRY_RUN = _dry not in ("0", "false", "False")
_fm = os.environ.get("STANDALONE_FORCE_MANUAL", "0")
FORCE_MANUAL_DATA = _fm in ("1", "true")
_sn = os.environ.get("STANDALONE_SKIP_NETWORK", "0")
SKIP_NETWORK = _sn in ("1", "true")
