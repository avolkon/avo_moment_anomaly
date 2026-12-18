# @title Константы: CONFIG и verify
CONFIG = {
    "seed": 42,
    "seq_len": 512,
    "stride_fit": 128,
    "stride_eval": 512,
    "main_series_id": 198,
    "main_fit_end": 40000,
    "main_val_end": 50000,
    "panel_series_ids": [198, 199, 152, 167, 195, 182, 209, 163],
    "PANEL_SERIES": 8,
    "panel_val_frac": 0.2,
    "MODEL_SIZE": "large",
    "model_size": "large",
    "MAX_EPOCHS_MAIN": 15,
    "max_epochs_main": 15,
    "MAX_EPOCHS_PANEL": 10,
    "max_epochs_panel": 10,
    "finetune_lr": 0.0001,
    "finetune_batch_size": 16,
    "finetune_patience": 3,
    "finetune_mask_ratio": 0.3,
    "finetune_grad_clip": 1.0,
    "inference_batch_size": 32,
    "threshold_rule": "max",
    "best_baseline": "B2_isolation_forest",
    "trial_run": False,
    "STAGE_TIMEOUT_S": 1200,
    "RUN_BUDGET_MIN": 150,
    "moment_commit": "38f7310ad594100747ca2a8357e9c7ca7d323e0e",
    "reductions_applied": [],
    "session_ceiling_min": 150,
    "extrapolation_minutes_raw": 111.80114736666665,
    "extrapolation_seconds": 6708.068842,
    "budget_justification": (
        "run #9: base run #8 + section7_auxiliary "
        "(overlap128, discord panel, VUS CPU, downsample ref); "
        "T≈6960s×1.3→155 мин."
    ),
    "section7_auxiliary": {
        "acf_min_lag": 10,
        "acf_max_lag": 5000,
        "acf_period_rule": "acf_argmax_band",
        "mad_window": 5120,
        "mad_k_grid": [3, 5, 7, 9],
        "random_adj_n_seeds": 20,
        "downsample_factor": 10,
        "discord_downsample": 10,
        "overlap_stride": 128,
    },
    "protocol_checkpoint": {
        "published_adj_best_f1": 0.96891,
        "hard_stop": "out_header_none_values_eq_txt",
        "unit_test_tolerance": 1e-06,
    },
    "config_sha256": (
        "fd658d96469e0b53a4c44856c935029098afb4cde9fe0d7f1bb3ec8bf3e00020"
    ),
}
MOMENT_COMMIT = "38f7310ad594100747ca2a8357e9c7ca7d323e0e"
OUT_FILE_SHA256 = (
    "afeabb56b00d9cba37a71a3ae3688b5528a73c899b16beafe3b75fc0992660a1"
)
SEQ_LEN, STRIDE_FIT, STRIDE_EVAL = 512, 128, 512
MAIN_FIT_END, MAIN_VAL_END = 40000, 50000
VAL_FRAC_MAIN = float(CONFIG.get("panel_val_frac", 0.2))
SEED = int(CONFIG["seed"])
SCORE_KINDS = [
    "se",
    "ae",
    "se_smooth64",
    "window_mse",
    "interleaved",
]
THRESHOLD_RULES = ["max", "q999", "q99", "mean3std"]
N_PASSES = 4
BASELINE_ORDER = [
    "B0_zscore",
    "B1_moving_average",
    "B2_isolation_forest",
]
MOMENT_MODEL_LARGE = "AutonLab/MOMENT-1-large"
MOMENT_MODEL_SMALL = "AutonLab/MOMENT-1-small"
PATCH_LEN = 8
PANEL_SERIES_IDS = [198, 199, 152, 167, 195, 182, 209, 163]
NOTEBOOK_ARTIFACTS: dict[str, object] = {}


def config_for_hash(c):
    """Словарь конфига без поля config_sha256."""
    return {k: v for k, v in c.items() if k != "config_sha256"}


def config_sha256(c):
    """Хэш канонического JSON конфигурации."""
    payload = json.dumps(
        config_for_hash(c),
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def verify_config_sha256(c):
    """Сверяет записанный config_sha256 с пересчётом."""
    s, h = c.get("config_sha256"), config_sha256(c)
    if s is not None and s != h:
        raise ValueError(f"config_sha256: {s} vs {h}")
    return h


SHA_START = verify_config_sha256(CONFIG)
print("config_sha256 (начало):", SHA_START)
if DRY_RUN:
    MODEL_RUNTIME_SIZE = "small"
    PANEL_RUN_IDS = PANEL_SERIES_IDS[:2]
    RUN_EPOCHS_MAIN = 1
    RUN_EPOCHS_PANEL = 1
    DEVICE = "cpu"
else:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Для полного прогона MOMENT-large нужен GPU (CUDA). "
            "В Colab выберите среду с GPU или задайте "
            "STANDALONE_DRY_RUN=1 для укороченного CPU-прогона."
        )
    MODEL_RUNTIME_SIZE = CONFIG.get("model_size", "large")
    PANEL_RUN_IDS = list(PANEL_SERIES_IDS)
    RUN_EPOCHS_MAIN = int(CONFIG["max_epochs_main"])
    RUN_EPOCHS_PANEL = int(CONFIG["max_epochs_panel"])
    DEVICE = "cuda"
MODEL_HF_ID = (
    MOMENT_MODEL_LARGE if MODEL_RUNTIME_SIZE == "large" else MOMENT_MODEL_SMALL
)
print("Протокол прогона:")
