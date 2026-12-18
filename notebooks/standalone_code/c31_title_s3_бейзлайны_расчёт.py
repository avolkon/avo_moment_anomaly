# @title §3: выбор лучшего бейзлайна на val и метрики на тесте 198
NOTEBOOK_ARTIFACTS.clear()
control_randomness(int(CONFIG['seed']))
reset(clear=True)
run_start_perf = time.perf_counter()
run_start_utc = datetime.now(timezone.utc).isoformat()
timing_rows: list[dict] = []
metrics_main_rows: list[dict] = []
panel_rows: list[dict] = []
sig_rows: list[dict] = []
ctx_198 = prepare_series_context(198, main_series=True)
dry_run = DRY_RUN
model_size = CONFIG.get('MODEL_SIZE', CONFIG.get('model_size', 'large'))
if dry_run or not torch.cuda.is_available():
    model_size = 'small'
device = DEVICE
panel_ids = list(CONFIG.get('panel_series_ids', PANEL_SERIES_IDS))
if dry_run:
    panel_ids = panel_ids[:2]
max_epochs_main = 1 if dry_run else int(CONFIG.get('MAX_EPOCHS_MAIN', 15))
max_epochs_panel = 1 if dry_run else int(CONFIG.get('MAX_EPOCHS_PANEL', 10))
batch_inf = int(CONFIG.get('inference_batch_size', 32))
batch_ft = int(CONFIG.get('finetune_batch_size', 16))
model_cache = None
model_zs = None
model_ft = None
bb_method = None
s7_selected_rows: list = []
set_context('full_run', '')

t_baselines = time.perf_counter()
set_context('baselines_main', 198)
with timed('select_best_baseline'):
    bb_auto, _ = bb_selection_val_rows(ctx_198['values'], ctx_198['splits']['val'], ctx_198['splits']['fit'], seed=int(CONFIG['seed']))
    bb_method = CONFIG.get('best_baseline') or bb_auto
    _, bb_rows = bb_selection_val_rows(ctx_198['values'], ctx_198['splits']['val'], ctx_198['splits']['fit'], seed=int(CONFIG['seed']))
    NOTEBOOK_ARTIFACTS['bb_selection_val'] = pd.DataFrame(bb_rows)
for method in ['B0_zscore', 'B1_moving_average', 'B2_isolation_forest']:
    with timed('baseline_evaluate_test', method=method):
        m = evaluate_baseline_on_test(method, ctx_198['values'], ctx_198['labels'], ctx_198['splits'], ctx_198['series'].anomaly, 'max')
    m['runtime_s'] = 0.0
    m['is_bb'] = int(method == bb_method)
    metrics_main_rows.append(m)
NOTEBOOK_ARTIFACTS['metrics_main'] = pd.DataFrame(metrics_main_rows)
timing_rows.append({'stage': 'baselines_main', 'seconds': time.perf_counter() - t_baselines})
show_df(NOTEBOOK_ARTIFACTS['metrics_main'], 'Метрики бейзлайнов на тесте 198')
show_df(NOTEBOOK_ARTIFACTS['bb_selection_val'], 'Выбор BB на val')
