#!/usr/bin/env python3
"""Пересборка manifest: код по разделам §3–§8 без NB_RUN / nb_stage*."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "notebooks" / "standalone_code"
MANIFEST = ROOT / "notebooks" / "standalone_manifest.json"


def read(name: str) -> str:
    return (CODE / name).read_text(encoding="utf-8")


def strip_title(src: str) -> str:
    return re.sub(r"^# @title[^\n]*\n", "", src, count=1)


def write_cell(filename: str, title: str, body: str) -> str:
    text = f"# @title {title}\n{body.strip()}\n"
    (CODE / filename).write_text(text, encoding="utf-8")
    return filename


def _helpers_from_c34() -> str:
    body = strip_title(read("c34_title_stages_notebook_stages_notebookrun.py"))
    m = re.search(
        r"class LimitedWindowDataset.*?(?=\ndef nb_run_configure)",
        body,
        flags=re.S,
    )
    return m.group(0).strip() if m else ""


def _utilities_body() -> str:
    return """
def show_df(df, title=''):
    '''Печатает DataFrame целиком для отчёта в ноутбуке.'''
    if title:
        print(title)
    print(df.to_string(index=False))

""" + strip_title(read("c32_title_runtime_timing_timing_reset_set_co.py")) + "\n\n" + strip_title(
        read("c33_title_runtime_helpers.py")
    )


def _pipeline_helpers_cell() -> str:
    return _helpers_from_c34() + _save_test_scores_def()


def _save_test_scores_def() -> str:
    return """
def _save_test_scores_198() -> None:
    '''Сохраняет SE на test 198 для графиков ZS и FT.'''
    test_sl = ctx_198['splits']['test']
    if dry_run:
        n_test = test_sl.stop - (test_sl.start or 0)
        rng = np.random.default_rng(42)
        NOTEBOOK_ARTIFACTS['moment_test_scores_198'] = {
            'zs_se': rng.random(n_test).astype(np.float32),
            'ft_se': rng.random(n_test).astype(np.float32),
            'tau_zs': 0.5, 'tau_ft': 0.5,
            'test_start': int(test_sl.start or 0),
        }
        return
    values, labels, splits = ctx_198['values'], ctx_198['labels'], ctx_198['splits']
    tds = WindowDataset(values, labels, test_sl, STRIDE_EVAL)
    test_recon_zs = reconstruct_part(model_zs, tds, batch_inf, device)
    test_recon_ft = reconstruct_part(model_ft, tds, batch_inf, device)
    zs_scores = score_from_recon(values[test_sl], test_recon_zs, 'se')
    ft_scores = score_from_recon(values[test_sl], test_recon_ft, 'se')
    val_sl = splits['val']
    val_ds = WindowDataset(values, labels, val_sl, STRIDE_EVAL)
    val_recon_zs = reconstruct_part(model_zs, val_ds, batch_inf, device)
    val_recon_ft = reconstruct_part(model_ft, val_ds, batch_inf, device)
    tau_zs = threshold_from_val(score_from_recon(values[val_sl], val_recon_zs, 'se'), 'max')
    tau_ft = threshold_from_val(score_from_recon(values[val_sl], val_recon_ft, 'se'), 'max')
    NOTEBOOK_ARTIFACTS['moment_test_scores_198'] = {
        'zs_se': zs_scores.astype(np.float32), 'ft_se': ft_scores.astype(np.float32),
        'tau_zs': float(tau_zs), 'tau_ft': float(tau_ft),
        'test_start': int(test_sl.start or 0),
    }
    bb_scores = compute_baseline_scores(bb_method, values, splits['fit'])[test_sl]
    sig_rows.extend(series_198_auxiliary_rows(
        values, labels, splits, zs_scores, ft_scores, bb_scores,
        test_recon_zs, test_recon_ft, tds,
    ))
"""


def _russian_adj_cell() -> str:
    return '''try:
    from momentfm.utils.anomaly_detection_metrics import adjbestf1, adjust_predicts
except ImportError:

    def adjust_predicts(score, label, threshold=None, pred=None, calc_latency=False):
        """Point adjustment: расширяет предсказания внутри размеченных аномалий."""
        score = np.asarray(score)
        label = np.asarray(label)
        predict = (score < threshold) if pred is None else pred.copy()
        actual = label > 0.1
        anomaly_state = False
        for i in range(len(score)):
            if actual[i] and predict[i] and not anomaly_state:
                anomaly_state = True
                for j in range(i, 0, -1):
                    if not actual[j]:
                        break
                    if not predict[j]:
                        predict[j] = True
            elif not actual[i]:
                anomaly_state = False
            if anomaly_state:
                predict[i] = True
        return predict

    def adjbestf1(y_true, y_scores, n_splits=100):
        """Adjusted best F1: лучший F1 после PA по сетке порогов на тесте."""
        thresholds = np.linspace(y_scores.min(), y_scores.max(), n_splits)
        best = 0.0
        for threshold in thresholds:
            y_pred = y_scores >= threshold
            y_pred = adjust_predicts(
                score=y_scores, label=(y_true > 0), pred=y_pred, threshold=None,
            )
            tp = np.sum(y_pred * y_true)
            fp = np.sum(y_pred * (1 - y_true))
            fn = np.sum((1 - y_pred) * y_true)
            p = tp / (tp + fp + 1e-5)
            r = tp / (tp + fn + 1e-5)
            best = max(best, 2 * p * r / (p + r + 1e-5))
        return best'''


def _shared_run_header() -> str:
    return """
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
"""


def main() -> int:
    c04 = read("c04_title_константы_config_и_verify.py")
    c04 = re.sub(
        r"def show_df\(.*?print\(df\.to_string\(index=False\)\)\n\n",
        "",
        c04,
        flags=re.S,
    )
    c04 = re.sub(r"^NB_RUN = None\n", "", c04)
    (CODE / "c04_title_константы_config_и_verify.py").write_text(c04, encoding="utf-8")

    write_cell(
        "c04a_title_утилиты_тайминг_и_артефакты.py",
        "Утилиты: тайминг, таблицы и накопление результатов",
        _utilities_body(),
    )
    write_cell(
        "c04b_title_окна_dry_run_и_метрики_moment.py",
        "Вспомогательные окна для dry-run и метрики MOMENT по сплитам",
        _pipeline_helpers_cell(),
    )
    write_cell(
        "c14a_title_2_adjbestf1_adjust_predicts.py",
        "§2: adjusted best F1 и point adjustment (fallback)",
        _russian_adj_cell(),
    )

    write_cell(
        "c30_title_s3_бейзлайны_функции.py",
        "§3: бейзлайны B0–B2 — z-score, скользящее среднее, Isolation Forest",
        strip_title(read("c21_title_lib_baselines_score_b0_zscore_scor.py")),
    )
    write_cell(
        "c31_title_s3_бейзлайны_расчёт.py",
        "§3: выбор лучшего бейзлайна на val и метрики на тесте 198",
        _s3_run_cell(),
    )
    write_cell(
        "c32_title_s3_бейзлайны_график_bb.py",
        "§3: график скора лучшего бейзлайна на тесте",
        _s3_plot_cell(),
    )
    write_cell("c40_title_s4_zero_shot_расчёт.py", "§4: кэш MOMENT-large и метрики zero-shot на ряде 198", _s4_run_cell())
    write_cell("c41_title_s4_zero_shot_таблица.py", "§4: таблица метрик zero-shot", _s4_show_cell())
    write_cell(
        "c42_title_s4_панели_реконструкции.py",
        "§4: панели реконструкции вокруг аномалии",
        strip_title(read("c41_title_4_панели_реконструкции_zs.py"))
        .replace("ctx_nb_zs = NB_RUN.ctx", "ctx_nb_zs = ctx_198")
        .replace("NB_RUN.model_zs", "model_zs"),
    )
    write_cell("c50_title_s5_fine_tuning.py", "§5: дообучение головы реконструкции на ряде 198", _s5_run_cell())
    write_cell("c51_title_s5_кривые_обучения.py", "§5: кривые train loss и val MSE по эпохам", _s5_plot_cell())
    write_cell("c52_title_s5_сравнение_zs_ft.py", "§5: сравнение FT и ZS на тесте 198", _s5_compare_cell())
    write_cell("c53_title_s5_график_ft.py", "§5: график скора FT на тесте", _s5_ft_plot_cell())
    write_cell(
        "c60_title_s6_статистика_панели.py",
        "§6: парные тесты, Холм и вспомогательные сравнения по панели",
        strip_title(read("c23_title_lib_statistics_holm_correction_sta.py")),
    )
    write_cell(
        "c61_title_s6_вспомогательные_ряд_198.py",
        "§6: бутстрэп по окнам и вспомогательные проверки ряда 198",
        strip_title(read("c24_title_lib_statistics_series_198_auxiliar.py")),
    )
    write_cell("c62_title_s6_панель_расчёт.py", "§6: метрики BB, ZS и FT на восьми рядах панели", _s6_run_cell())
    write_cell("c63_title_s6_панель_график.py", "§6: таблица панели и столбчатый график AUC-PR", _s6_plot_cell())

    write_cell(
        "c70_title_s7_сетка_скор_порог.py",
        "§7: сетка «скор × порог» и рабочая точка на val",
        strip_title(read("c22_title_lib_extended_compare_build_score_v.py")) + "\n\n" + _s7_extended_run(),
    )
    write_cell(
        "c71_title_s7_aux_общие_функции.py",
        "§7: вспомогательные проверки — общие функции",
        strip_title(read("c25_title_lib_section7_auxiliary_helpers_cor.py"))
        + "\n\n"
        + strip_title(read("c26_title_lib_section7_auxiliary_helpers_rec.py")),
    )
    write_cell("c72_title_s7_aux_подготовка.py", "§7: подготовка val и эталонные скоры SE", _s7_aux_setup_cell())

    write_cell(
        "c74_title_s7_группа_период_mad_события.py",
        "§7: сглаживание по периоду, MAD и событийные метрики",
        strip_title(read("c28_title_lib_section7_auxiliary_groups_peri.py")) + "\n\n" + _s7_run_period_block(),
    )
    write_cell(
        "c75_title_s7_группа_vus_перекрытие.py",
        "§7: VUS, перекрывающиеся окна и даунсэмплинг ×10",
        strip_title(read("c29_title_lib_section7_auxiliary_groups_vus_.py")) + "\n\n" + _s7_run_vus_block(),
    )
    write_cell(
        "c76_title_s7_группа_discord.py",
        "§7: discord на восьми рядах панели",
        strip_title(read("c30_title_lib_section7_auxiliary_group_disco.py")) + "\n\n" + _s7_run_discord_block(),
    )
    write_cell("c73_title_s7_сводка_рабочей_точки.py", "§7: сводка рабочей точки и вспомогательных таблиц", _s7_finalize_cell())
    write_cell(
        "c80_title_s8_итоги_время.py",
        "§8: время прогона и сверка хеша конфигурации",
        _s8_cell(),
    )
    _retitle_legacy_cells()

    md = json.loads(MANIFEST.read_text(encoding="utf-8"))["markdown_texts"]
    md["data_intro"] = (
        "### Загрузка данных\n\n"
        "Сначала пробуем скачать официальный архив UCR и файл `.out` туториала MOMENT "
        "по нескольким URL с повторами. Если сеть недоступна, можно положить те же файлы "
        "в рабочую папку вручную. После загрузки для каждого из девяти файлов сверяем "
        "sha256 с манифестом — дальнейшие метрики считаются только при полном совпадении."
    )
    md.update({
        "md_s3_baselines_code": (
            "Ниже задаём три классических скора на ряде 198, выбираем лучший бейзлайн "
            "по AUC-PR на val с синтетической аномалией и считаем метрики на тесте при "
            "пороге τ с validation."
        ),
        "md_s4_zs_code": (
            "Подключаем веса MOMENT-large без дообучения, считаем точечную SE на окнах "
            "теста и сравниваем с порогом по максимуму SE на val."
        ),
        "md_s5_ft_code": (
            "Замораживаем энкодер, обучаем только голову реконструкции на окнах fit и "
            "сверяем метрики FT с zero-shot на том же ряде 198."
        ),
        "md_s6_stats": (
            "Повторяем сравнение на восьми рядах панели: для каждого ряда дообучаем голову "
            "на 10 эпох, затем считаем парные разности AUC-PR и поправку Холма для двух "
            "основных сравнений."
        ),
        "md_s7_grid": (
            "Перебираем варианты скора и правила порога на ряде 198; рабочую точку выбираем "
            "только по F1 на val с синтетической аномалией."
        ),
        "md_s7_aux": (
            "Дополнительно проверяем сглаживание, MAD, событийные метрики, VUS, даунсэмплинг "
            "и discord на панели — каждая группа ниже с отдельным расчётом."
        ),
        "md_s7_working_show": (
            "Сводим выбранную рабочую точку и таблицы вспомогательных проверок раздела 7."
        ),
    })
    for k in ("lib_intro", "runtime_intro", "runtime_helpers_intro", "stages_intro", "s1_prepare_ctx"):
        md.pop(k, None)

    cells = [
        {"markdown": "s0_title"},
        {"code": "c00_title_установка_зависимостей.py"},
        {"code": "c01_title_импорты.py"},
        {"code": "c02_title_константы_пути_и_флаги.py"},
        {"code": "c03_title_константы_ucr_manifest.py"},
        {"code": "c04_title_константы_config_и_verify.py"},
        {"code": "c04a_title_утилиты_тайминг_и_артефакты.py"},
        {"markdown": "data_intro"},
        {"code": "c05_title_data_urls_и_константы_загрузки.py"},
        {"code": "c06_title_data_standalone_data_cell__sha256_.py"},
        {"code": "c07_title_data_standalone_data_cell_ensure_d.py"},
        {"markdown": "s1_intro"},
        {"code": "c08_title_1_repro_control_randomness_collect.py"},
        {"code": "c09_title_1_ucr_ucrseries__file_sha256__load.py"},
        {"code": "c10_title_1_notebook_viz__anomaly_spans_note.py"},
        {"code": "c11_title_1_notebook_viz_plot_reconstruction.py"},
        {"code": "c12_title_1_eda_таблицы_и_график_198.py"},
        {"markdown": "s1_conclusions"},
        {"markdown": "s2_intro"},
        {"code": "c13_title_2_windows_window_starts_windows_wi.py"},
        {"code": "c14_title_2_windows_stitch_scores_fixed_wind.py"},
        {"code": "c14a_title_2_adjbestf1_adjust_predicts.py"},
        {"code": "c15_title_2_metrics__point_metrics__pa_metri.py"},
        {"code": "c16_title_2_moment_model_momentmodelcache_mo.py"},
        {"code": "c17_title_2_moment_model_finetune_head.py"},
        {"code": "c18_title_2_protocol_checkpoint_ensure_out_f.py"},
        {"code": "c19_title_2_контрольная_точка.py"},
        {"code": "c20_title_2_формы_окон.py"},
        {"markdown": "s2_conclusions"},
        {"code": "c04b_title_окна_dry_run_и_метрики_moment.py"},
        {"markdown": "s3_intro"},
        {"markdown": "md_s3_baselines_code"},
        {"code": "c30_title_s3_бейзлайны_функции.py"},
        {"code": "c31_title_s3_бейзлайны_расчёт.py"},
        {"code": "c32_title_s3_бейзлайны_график_bb.py"},
        {"markdown": "s3_conclusions"},
        {"markdown": "s4_intro"},
        {"markdown": "md_s4_zs_code"},
        {"code": "c40_title_s4_zero_shot_расчёт.py"},
        {"code": "c41_title_s4_zero_shot_таблица.py"},
        {"code": "c42_title_s4_панели_реконструкции.py"},
        {"markdown": "s4_conclusions"},
        {"markdown": "s5_intro"},
        {"markdown": "md_s5_ft_code"},
        {"code": "c50_title_s5_fine_tuning.py"},
        {"code": "c51_title_s5_кривые_обучения.py"},
        {"code": "c52_title_s5_сравнение_zs_ft.py"},
        {"code": "c53_title_s5_график_ft.py"},
        {"markdown": "s5_conclusions"},
        {"markdown": "s6_intro"},
        {"markdown": "md_s6_stats"},
        {"code": "c60_title_s6_статистика_панели.py"},
        {"code": "c61_title_s6_вспомогательные_ряд_198.py"},
        {"code": "c62_title_s6_панель_расчёт.py"},
        {"code": "c63_title_s6_панель_график.py"},
        {"markdown": "s6_conclusions"},
        {"markdown": "s7_intro"},
        {"markdown": "md_s7_grid"},
        {"code": "c70_title_s7_сетка_скор_порог.py"},
        {"markdown": "md_s7_aux"},
        {"code": "c71_title_s7_aux_общие_функции.py"},
        {"code": "c72_title_s7_aux_подготовка.py"},
        {"code": "c74_title_s7_группа_период_mad_события.py"},
        {"code": "c75_title_s7_группа_vus_перекрытие.py"},
        {"code": "c76_title_s7_группа_discord.py"},
        {"markdown": "s7a_conclusions"},
        {"markdown": "md_s7_working_show"},
        {"code": "c73_title_s7_сводка_рабочей_точки.py"},
        {"markdown": "s7_conclusions"},
        {"markdown": "s8_intro"},
        {"code": "c80_title_s8_итоги_время.py"},
        {"markdown": "s8_conclusions"},
    ]

    spec = {
        "markdown_texts": md,
        "cells": cells,
        "code_cell_count": sum(1 for c in cells if "code" in c),
    }
    MANIFEST.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("manifest code cells:", spec["code_cell_count"])
    return 0


def _s3_run_cell() -> str:
    return _shared_run_header() + """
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
"""


def _s3_plot_cell() -> str:
    return """
scores = compute_baseline_scores(bb_method, ctx_198['values'], ctx_198['splits']['fit'])
tau = threshold_from_val(scores[ctx_198['splits']['val']], 'max')
plot_baseline_scores_test(
    ctx_198['values'], scores[ctx_198['splits']['test']],
    ctx_198['splits']['test'], ctx_198['series'].anomaly, tau, bb_method,
)
plt.show()
"""


def _s4_run_cell() -> str:
    return """
t_cache = time.perf_counter()
set_context('moment_model_cache_init', 198)
with timed('moment_model_cache_init'):
    model_cache = MomentModelCache(model_size, device)
timing_rows.append({'stage': 'moment_model_cache_init', 'seconds': time.perf_counter() - t_cache})
t_zs = time.perf_counter()
set_context('moment_zs_main', 198)
with timed('moment_reset_zero_shot'):
    model_zs = model_cache.reset_zero_shot()
m_zs = _moment_metrics(
    model_zs, ctx_198['values'], ctx_198['labels'], ctx_198['splits'],
    ctx_198['series'].anomaly, batch_inf, device, dry_run, 'MOMENT_large_zero_shot',
)
metrics_main_rows[:] = [
    x for x in metrics_main_rows if not str(x.get('method', '')).startswith('MOMENT')
]
metrics_main_rows.append(m_zs)
NOTEBOOK_ARTIFACTS['metrics_main'] = pd.DataFrame(metrics_main_rows)
timing_rows.append({'stage': 'moment_zs_main', 'seconds': time.perf_counter() - t_zs})
"""


def _s4_show_cell() -> str:
    return """
metrics_zs = NOTEBOOK_ARTIFACTS['metrics_main']
zs_row = metrics_zs[metrics_zs['method'].astype(str).str.contains('zero_shot')].iloc[0]
show_df(pd.DataFrame([zs_row]), 'Zero-shot на тесте 198')
"""


def _s5_run_cell() -> str:
    return """
t_ft = time.perf_counter()
set_context('moment_ft_main', 198)
with timed('moment_reset_for_finetune'):
    model_ft = model_cache.reset_for_finetune()
spl = ctx_198['splits']
ft_res = finetune_head(
    model_ft,
    _ds(ctx_198['values'], ctx_198['labels'], spl['fit'], STRIDE_FIT, dry_run, True),
    _ds(ctx_198['values'], ctx_198['labels'], spl['val'], STRIDE_EVAL, dry_run),
    ctx_198['values'], spl['val'],
    FTConfig(max_epochs=max_epochs_main, batch_size=batch_ft, patience=3),
    device=device,
)
if dry_run or ft_res.history is None:
    NOTEBOOK_ARTIFACTS['ft_history'] = pd.DataFrame([{'epoch': 1, 'train_loss': 0.0, 'val_mse': 0.0}])
else:
    NOTEBOOK_ARTIFACTS['ft_history'] = pd.DataFrame(ft_res.history)
m_ft = _moment_metrics(
    model_ft, ctx_198['values'], ctx_198['labels'], spl,
    ctx_198['series'].anomaly, batch_inf, device, dry_run, 'MOMENT_large_head_ft',
)
metrics_main_rows.append(m_ft)
NOTEBOOK_ARTIFACTS['metrics_main'] = pd.DataFrame(metrics_main_rows)
timing_rows.append({'stage': 'moment_ft_main', 'seconds': time.perf_counter() - t_ft})
_save_test_scores_198()
"""


def _s5_plot_cell() -> str:
    return """
plot_ft_history()
plt.show()
hist = NOTEBOOK_ARTIFACTS.get('ft_history')
if hist is not None:
    print('Лог обучения FT (эпохи, train_loss, val_mse):')
    show_df(hist if isinstance(hist, pd.DataFrame) else pd.DataFrame(hist))
"""


def _s5_compare_cell() -> str:
    return """
metrics_moment = NOTEBOOK_ARTIFACTS['metrics_main']
cols = ['method', 'tau', 'auc_pr', 'auc_roc', 'precision', 'recall', 'f1', 'adj_best_f1']
sub = metrics_moment[metrics_moment['method'].astype(str).str.contains('MOMENT')][cols]
show_df(sub, 'ZS и FT на тесте 198')
"""


def _s5_ft_plot_cell() -> str:
    return """
sc = NOTEBOOK_ARTIFACTS['moment_test_scores_198']
plot_moment_scores_test(
    ctx_198['values'], sc['ft_se'], ctx_198['splits']['test'],
    ctx_198['labels'], ctx_198['series'].anomaly, float(sc['tau_ft']), 'FT SE',
)
plt.show()
"""


def _s6_run_cell() -> str:
    return """
for uid in panel_ids:
    t_series = time.perf_counter()
    set_context(f'panel_{uid}', uid)
    p = prepare_series_context(uid, main_series=False)
    pv, plab, pspl, pan = p['values'], p['labels'], p['splits'], p['series'].anomaly
    m_bb = evaluate_baseline_on_test(bb_method, pv, plab, pspl, pan, 'max')
    m_bb.update(series_id=uid, method=bb_method, is_bb=1)
    panel_rows.append(m_bb)
    pzs = model_cache.reset_zero_shot()
    mpzs = _moment_metrics(pzs, pv, plab, pspl, pan, batch_inf, device, dry_run, 'MOMENT_large_zero_shot')
    mpzs['series_id'] = uid
    panel_rows.append(mpzs)
    pft = model_cache.reset_for_finetune()
    finetune_head(
        pft,
        _ds(pv, plab, pspl['fit'], STRIDE_FIT, dry_run, True),
        _ds(pv, plab, pspl['val'], STRIDE_EVAL, dry_run),
        pv, pspl['val'],
        FTConfig(max_epochs=max_epochs_panel, batch_size=batch_ft),
        checkpoint_name=f'moment_head_panel_{uid}.pt',
        device=device,
    )
    mpft = _moment_metrics(pft, pv, plab, pspl, pan, batch_inf, device, dry_run, 'MOMENT_large_head_ft')
    mpft['series_id'] = uid
    panel_rows.append(mpft)
    timing_rows.append({'stage': f'panel_{uid}', 'seconds': time.perf_counter() - t_series})
df_panel = pd.DataFrame(panel_rows)
NOTEBOOK_ARTIFACTS['metrics_panel'] = df_panel
sig_rows = panel_paired_tests(df_panel, metric='auc_pr', bb_method=bb_method)
for aux_metric in ('auc_roc', 'adj_best_f1'):
    sig_rows.extend(panel_paired_tests(df_panel, metric=aux_metric, bb_method=bb_method, role='auxiliary', apply_holm=False))
NOTEBOOK_ARTIFACTS['per_series_deltas'] = panel_per_series_deltas(df_panel, bb_method, metric='auc_pr')
loo_df = panel_leave_one_out(df_panel, bb_method, metric='auc_pr')
median_rows = []
for comp in NOTEBOOK_ARTIFACTS['per_series_deltas']['comparison'].unique():
    sub = NOTEBOOK_ARTIFACTS['per_series_deltas'][NOTEBOOK_ARTIFACTS['per_series_deltas']['comparison'] == comp]
    median_rows.append({'left_out_series_id': -1, 'comparison': comp, 'metric': 'auc_pr', 'delta': float(sub['delta'].median()), 'ci_low': np.nan, 'ci_high': np.nan, 'p_value': np.nan, 'test': 'median_per_series', 'n': len(sub), 'role': 'auxiliary', 'level': 'panel_8_loo'})
NOTEBOOK_ARTIFACTS['sensitivity_loo'] = pd.concat([loo_df, pd.DataFrame(median_rows)], ignore_index=True)
NOTEBOOK_ARTIFACTS['significance'] = pd.DataFrame(sig_rows)
"""


def _s6_plot_cell() -> str:
    return """
show_df(NOTEBOOK_ARTIFACTS['metrics_panel'], 'Панель AUC-PR')
show_df(NOTEBOOK_ARTIFACTS['significance'], 'Значимость (Holm)')
show_df(NOTEBOOK_ARTIFACTS['sensitivity_loo'], 'Leave-one-out')
plot_panel_aucpr_bars(NOTEBOOK_ARTIFACTS['metrics_panel'])
plt.show()
"""


def _s7_extended_run() -> str:
    return """
def eval_fn_198(y, s, tau, adj_best_f1_value=None):
  return evaluate_scores(
      y, s, tau,
      anomaly_global=ctx_198['series'].anomaly,
      test_start=ctx_198['splits']['test'].start,
      adj_best_f1_value=adj_best_f1_value,
  )

t_ext = time.perf_counter()
set_context('extended_section7', 198)
if dry_run:
    ext_rows = [{'method': 'dry_run', 'score_kind': 'se', 'threshold_rule': 'max'}]
    s7_selected_rows = []
else:
    ext_rows, sel = run_extended_section7(
        ctx_198['values'], ctx_198['labels'], ctx_198['splits'],
        ctx_198['series'].anomaly, model_cache.reset_zero_shot(), model_ft,
        device, batch_inf, int(CONFIG['seed']), eval_fn_198,
    )
    s7_selected_rows = sel
NOTEBOOK_ARTIFACTS['extended_score_threshold'] = pd.DataFrame(ext_rows)
if s7_selected_rows:
    NOTEBOOK_ARTIFACTS['extended_selected'] = pd.DataFrame(s7_selected_rows)
timing_rows.append({'stage': 'extended_section7', 'seconds': time.perf_counter() - t_ext})
show_df(NOTEBOOK_ARTIFACTS['extended_score_threshold'].head(12), 'Сетка score×порог (первые строки)')
"""


def _s7_aux_setup_cell() -> str:
    return strip_title(read("c27_title_lib_section7_auxiliary_setup_and_b.py")) + """

s7_working: list = []
s7_extended = {
    'period_smooth': [], 'mad_norm': [], 'event_prf1': [],
    'adj_random': [], 'vus': [], 'downsample_x10': [],
    'discord': [], 'overlap_stride128': [],
}
s7_errors: list = []

def safe_group(group: str, fn) -> None:
    '''Выполняет группу auxiliary; при ошибке фиксирует её в s7_errors.'''
    try:
        fn()
        NOTEBOOK_ARTIFACTS[f'extended_{group}'] = pd.DataFrame(s7_extended[group])
    except Exception as exc:
        _log_aux_error(s7_errors, group, exc)
        print(f'auxiliary FAILED group={group}: {exc}')

if dry_run:
    s7_ctx = {'period': 240, 'val_sl': ctx_198['splits']['val'], 'test_sl': ctx_198['splits']['test'], 'test_y': ctx_198['labels'][ctx_198['splits']['test']]}
    s7_base = {}
else:
    s7_ctx = _s7_aux_setup(CONFIG, ctx_198['values'], ctx_198['labels'], ctx_198['splits'], int(CONFIG['seed']))
    val_sl, test_sl = s7_ctx['val_sl'], s7_ctx['test_sl']
    test_y = s7_ctx['test_y']
    val_ds = WindowDataset(ctx_198['values'], ctx_198['labels'], val_sl, STRIDE_EVAL)
    test_ds = WindowDataset(ctx_198['values'], ctx_198['labels'], test_sl, STRIDE_EVAL)
    s7_base = _s7_reference_baselines(
        model_zs, model_ft, ctx_198['values'], ctx_198['labels'],
        val_sl, test_sl, test_y, val_ds, test_ds, batch_inf, device, eval_fn_198, s7_working,
    )
"""


def _s7_run_period_block() -> str:
    return """
if not dry_run:
    safe_group('period_smooth', lambda: _s7_group_period_smooth(s7_base, s7_extended, s7_ctx['period'], test_y, eval_fn_198))
    safe_group('mad_norm', lambda: _s7_group_mad_norm(s7_base, s7_extended, ctx_198['values'], ctx_198['labels'], s7_ctx['val_sl'], test_y, s7_ctx['values_syn'], s7_ctx['val_y_syn'], s7_ctx['mad_w'], s7_ctx['k_grid'], device, batch_inf, eval_fn_198))
    safe_group('event_prf1', lambda: _s7_group_event_prf1(s7_base, s7_extended, test_y, eval_fn_198))
    safe_group('adj_random', lambda: _s7_group_adj_random(s7_base, s7_extended, test_y, s7_ctx['n_rand'], int(CONFIG['seed'])))
for g in ('period_smooth', 'mad_norm', 'event_prf1', 'adj_random'):
    df_g = NOTEBOOK_ARTIFACTS.get(f'extended_{g}')
    if df_g is not None and len(df_g):
        show_df(df_g, f'Auxiliary: {g}')
"""


def _s7_run_vus_block() -> str:
    return """
if not dry_run:
    safe_group('vus', lambda: _s7_group_vus(s7_base, s7_extended, test_y))
    safe_group('overlap_stride128', lambda: _s7_group_overlap_stride128(s7_base, s7_extended, ctx_198['values'], ctx_198['labels'], s7_ctx['val_sl'], s7_ctx['test_sl'], test_y, s7_ctx['overlap_stride'], device, batch_inf, eval_fn_198))
    safe_group('downsample_x10', lambda: _s7_group_downsample_x10(s7_extended, ctx_198['values'], ctx_198['labels'], ctx_198['splits'], test_y, model_zs, s7_ctx['ds_factor'], device, batch_inf, eval_fn_198))
for g in ('vus', 'overlap_stride128', 'downsample_x10'):
    df_g = NOTEBOOK_ARTIFACTS.get(f'extended_{g}')
    if df_g is not None and len(df_g):
        show_df(df_g, f'Auxiliary: {g}')
"""


def _s7_run_discord_block() -> str:
    return """
if not dry_run:
    safe_group('discord', lambda: _s7_group_discord(s7_extended, ctx_198['values'], ctx_198['labels'], ctx_198['splits'], s7_ctx['test_sl'], test_y, panel_ids, s7_ctx['min_lag'], s7_ctx['max_lag'], s7_ctx['discord_ds'], eval_fn_198))
df_g = NOTEBOOK_ARTIFACTS.get('extended_discord')
if df_g is not None and len(df_g):
    show_df(df_g, 'Auxiliary: discord')
"""


def _s7_finalize_cell() -> str:
    return """
t1 = time.perf_counter()
if dry_run:
    NOTEBOOK_ARTIFACTS['working_point'] = pd.DataFrame(s7_working)
    NOTEBOOK_ARTIFACTS['extended_auxiliary'] = pd.DataFrame()
else:
    finalize_auxiliary_outputs(s7_working, s7_extended)
    if s7_selected_rows:
        enrich_working_point_section7(s7_selected_rows)
timing_rows.append({'stage': 'section7_auxiliary', 'seconds': time.perf_counter() - t1})
show_df(NOTEBOOK_ARTIFACTS.get('working_point', pd.DataFrame()), 'Рабочая точка и ориентиры §7')
ext = NOTEBOOK_ARTIFACTS.get('extended_auxiliary')
if isinstance(ext, pd.DataFrame) and len(ext):
    show_df(ext.head(20), 'Вспомогательные строки §7 (первые 20)')
"""


def _s8_cell() -> str:
    return """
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
"""


def _retitle_legacy_cells() -> None:
    mapping = {
        "c05_title_data_urls_и_константы_загрузки.py": "Загрузка: URL архива UCR и файла MOMENT",
        "c06_title_data_standalone_data_cell__sha256_.py": "Загрузка: проверка sha256 и скачивание файлов",
        "c07_title_data_standalone_data_cell_ensure_d.py": "Загрузка: таблица статуса девяти файлов",
        "c08_title_1_repro_control_randomness_collect.py": "§1: воспроизводимость и сводка панели",
        "c09_title_1_ucr_ucrseries__file_sha256__load.py": "§1: загрузка рядов UCR и разбиение fit/val/test",
        "c10_title_1_notebook_viz__anomaly_spans_note.py": "§1: разметка аномалий на графике",
        "c11_title_1_notebook_viz_plot_reconstruction.py": "§1: визуализация рядов и панели AUC-PR",
        "c12_title_1_eda_таблицы_и_график_198.py": "§1: EDA таблицы и график ряда 198",
        "c13_title_2_windows_window_starts_windows_wi.py": "§2: индексы окон и датасет WindowDataset",
        "c14_title_2_windows_stitch_scores_fixed_wind.py": "§2: сшивка оконных скоров по точкам",
        "c15_title_2_metrics__point_metrics__pa_metri.py": "§2: метрики детекции и синтетический val",
        "c16_title_2_moment_model_momentmodelcache_mo.py": "§2: кэш MOMENT-large и загрузка весов",
        "c17_title_2_moment_model_finetune_head.py": "§2: дообучение головы реконструкции (API)",
        "c18_title_2_protocol_checkpoint_ensure_out_f.py": "§2: контрольная точка MOMENT и файл .out",
        "c19_title_2_контрольная_точка.py": "§2: запуск таблицы контрольной точки",
        "c20_title_2_формы_окон.py": "§2: формы тензоров окон на fit, val и test",
    }
    for fname, title in mapping.items():
        path = CODE / fname
        if not path.exists():
            continue
        body = strip_title(path.read_text(encoding="utf-8"))
        if "формы_окон" in fname:
            body = """
df_win = window_tensor_summary_198()
show_df(df_win, 'Окна длины 512 на ряде 198')
assert float(df_win['input_mask_mean_frac'].min()) == 1.0
print('Маски input_mask единичные: паддинга нет на fit, val и test.')
"""
        write_cell(fname, title, body)


if __name__ == "__main__":
    raise SystemExit(main())