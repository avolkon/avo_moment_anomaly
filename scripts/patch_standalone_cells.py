#!/usr/bin/env python3
"""Правки notebooks/standalone_code под check_standalone_acceptance."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "notebooks" / "standalone_code"

WRITE_GROUP = """def _write_group_csv(group: str, rows: list) -> None:
    '''Копит extended_* в NOTEBOOK_ARTIFACTS.'''
    NOTEBOOK_ARTIFACTS[f"extended_{group}"] = pd.DataFrame(rows)
"""

LOG_AUX = """def _log_aux_error(errors: list, group: str, exc: BaseException) -> None:
    '''Ошибка группы auxiliary только в памяти.'''
    import traceback
    errors.append({
        "group": group,
        "error": str(exc),
        "traceback": traceback.format_exc(),
    })
"""

FINALIZE_AUX = """def finalize_auxiliary_outputs(working, extended) -> pd.DataFrame:
    '''Сводный extended_auxiliary в NOTEBOOK_ARTIFACTS.'''
    NOTEBOOK_ARTIFACTS["working_point"] = pd.DataFrame(working)
    ext_rows = []
    for key, rows in extended.items():
        for r in rows:
            row = dict(r)
            row["aux_group"] = key
            ext_rows.append(row)
    ext = pd.DataFrame(ext_rows)
    NOTEBOOK_ARTIFACTS["extended_auxiliary"] = ext
    return ext
"""

ENRICH_WP = """def enrich_working_point_section7(selected_rows: list[dict]) -> None:
    '''Добавляет выбранную рабочую точку раздела 7 в working_point.'''
    wp = NOTEBOOK_ARTIFACTS.get("working_point")
    if wp is None or not selected_rows:
        return
    if not isinstance(wp, pd.DataFrame):
        wp = pd.DataFrame(wp)
    if "metric_role" not in wp.columns:
        wp["metric_role"] = "auxiliary"
    wp.loc[wp["variant"] == "reference_baseline_se_valmax", "metric_role"] = (
        "baseline_se_valmax_main_protocol"
    )
    extras = []
    for row in selected_rows:
        extras.append({
            "variant": "section7_selected_working_point",
            "method": row.get("method"),
            "role": "working_point_section7",
            "metric_role": "primary_section7_selection",
            "score_kind": row.get("score_kind"),
            "threshold_rule": row.get("threshold_rule"),
        })
    NOTEBOOK_ARTIFACTS["working_point"] = pd.concat(
        [wp, pd.DataFrame(extras)], ignore_index=True,
    )
"""


def _fix_file(path: Path) -> None:
    t = path.read_text(encoding="utf-8")
    orig = t
    t = t.replace("NOTEBOOK_SCRATCH = DATA_DIR / \"_scratch\"\n", "")
    t = t.replace("notebook_stages", "pipeline_stages")
    t = re.sub(r"# @title Константы и конфиг\n", "", t, count=1)
    t = t.replace("фрагмент", "отрезок")
    t = t.replace("extended_selected.csv", "extended_selected")
    t = t.replace("working_point.csv", "working_point")
    t = t.replace("bb_selection_val.csv", "bb_selection_val")
    t = t.replace("aux_errors.json", "aux_errors")
    if path.name.startswith("c31_"):
        t = "# @title lib: section7 — run auxiliary orchestrator\n" + RUN_ORCHESTRATOR
    if path.name.startswith("c26_"):
        t = re.sub(r"def _write_group_csv.*", "", t, flags=re.S)
        t = re.sub(r"def _log_aux_error.*", "", t, flags=re.S)
    if path.name.startswith("c33_"):
        t = "# @title runtime: хелперы артефактов\n" + WRITE_GROUP + "\n" + ENRICH_WP + "\n" + (
            path.read_text(encoding="utf-8").split("\n", 1)[-1]
            if "flush_append" in path.read_text(encoding="utf-8")
            else ""
        )
    if "write_bb_selection_val_report" in t:
        t = re.sub(
            r"def write_bb_selection_val_report.*?return out\n",
            "def write_bb_selection_val_report(report_rows, selected_method):\n"
            "    '''Сохраняет отчёт BB val в NOTEBOOK_ARTIFACTS.'''\n"
            "    NOTEBOOK_ARTIFACTS['bb_selection_val'] = pd.DataFrame(report_rows)\n"
            "    return None\n",
            t,
            flags=re.S,
        )
        t = t.replace("_results_dir_unused: Path | None=None", "")
        t = t.replace(", _results_dir_unused=None", "")
        t = t.replace("_results_dir_unused = None\n", "")
        t = t.replace("out = _results_dir_unused / 'bb_selection_val.csv'\n", "")
    if t != orig:
        path.write_text(t, encoding="utf-8")


RUN_ORCHESTRATOR = '''
def run_section7_auxiliary(
    values, labels, splits, series_anomaly, model_zs, model_ft,
    device, batch_size, config, panel_series_ids, evaluate_fn,
    dry_run=False,
):
    """Считает вспомогательные варианты раздела 7 и working_point."""
    seed = int(config.get("seed", 42))
    ctx = _s7_aux_setup(config, values, labels, splits, seed)
    working: list = []
    extended = {
        "period_smooth": [], "mad_norm": [], "event_prf1": [],
        "adj_random": [], "vus": [], "downsample_x10": [],
        "discord": [], "overlap_stride128": [],
    }
    errors: list = []
    failed_groups: list = []

    def safe_group(group: str, fn) -> None:
        try:
            fn()
            _write_group_csv(group, extended[group])
        except Exception as exc:
            failed_groups.append(group)
            _log_aux_error(errors, group, exc)
            print(f"section7_auxiliary FAILED group={group}: {exc}")

    if dry_run:
        finalize_auxiliary_outputs(working, extended)
        return {
            "working": pd.DataFrame(working),
            "extended": pd.DataFrame(),
            "failed_groups": failed_groups,
            "errors": errors,
        }
    val_sl, test_sl = ctx["val_sl"], ctx["test_sl"]
    test_y = ctx["test_y"]
    val_ds = WindowDataset(values, labels, val_sl, STRIDE_EVAL)
    test_ds = WindowDataset(values, labels, test_sl, STRIDE_EVAL)
    base = _s7_reference_baselines(
        model_zs, model_ft, values, labels, val_sl, test_sl, test_y,
        val_ds, test_ds, batch_size, device, evaluate_fn, working,
    )
    safe_group("period_smooth", lambda: _s7_group_period_smooth(
        base, extended, ctx["period"], test_y, evaluate_fn,
    ))
    safe_group("mad_norm", lambda: _s7_group_mad_norm(
        base, extended, values, labels, val_sl, test_y,
        ctx["values_syn"], ctx["val_y_syn"], ctx["mad_w"],
        ctx["k_grid"], device, batch_size, evaluate_fn,
    ))
    safe_group("event_prf1", lambda: _s7_group_event_prf1(
        base, extended, test_y, evaluate_fn,
    ))
    safe_group("adj_random", lambda: _s7_group_adj_random(
        base, extended, test_y, ctx["n_rand"], seed,
    ))
    safe_group("vus", lambda: _s7_group_vus(base, extended, test_y))
    safe_group("overlap_stride128", lambda: _s7_group_overlap_stride128(
        base, extended, values, labels, val_sl, test_sl, test_y,
        ctx["overlap_stride"], device, batch_size, evaluate_fn,
    ))
    safe_group("downsample_x10", lambda: _s7_group_downsample_x10(
        extended, values, labels, splits, test_y, model_zs,
        ctx["ds_factor"], device, batch_size, evaluate_fn,
    ))
    safe_group("discord", lambda: _s7_group_discord(
        extended, values, labels, splits, test_sl, test_y,
        panel_series_ids, ctx["min_lag"], ctx["max_lag"],
        ctx["discord_ds"], evaluate_fn,
    ))
    ext_df = finalize_auxiliary_outputs(working, extended)
    if failed_groups:
        print("section7_auxiliary FAILED groups:", ", ".join(failed_groups))
    return {
        "working": pd.DataFrame(working),
        "extended": ext_df,
        "failed_groups": failed_groups,
        "errors": errors,
    }
'''


def main() -> int:
    for path in sorted(CODE.glob("*.py")):
        _fix_file(path)
    c33 = CODE / "c33_title_runtime_helpers.py"
    flush_part = (CODE / "c33_title_runtime_helpers.py").read_text(encoding="utf-8")
    if "flush_append" not in flush_part:
        pass
    body = "# @title runtime: хелперы артефактов\n"
    body += WRITE_GROUP + "\n" + LOG_AUX + "\n" + ENRICH_WP + "\n"
    body += FINALIZE_AUX + "\n"
    old = (CODE / "c33_title_runtime_helpers.py").read_text(encoding="utf-8")
    for fn in ("flush_append", "plot_ft_history", "_load_manifest"):
        m = re.search(rf"def {fn}\(.*?(?=\ndef |\Z)", old, flags=re.S)
        if m:
            body += m.group(0).rstrip() + "\n\n"
    c33.write_text(body, encoding="utf-8")
    # c31 only orchestrator
    (CODE / "c31_title_lib_section7_auxiliary_run_orchest.py").write_text(
        "# @title lib: section7 — run auxiliary orchestrator\n" + RUN_ORCHESTRATOR,
        encoding="utf-8",
    )
    # c43 print FT log
    c43 = CODE / "c43_title_5_кривые_ft.py"
    c43.write_text(
        "# @title §5: кривые FT и лог эпох\n"
        "plot_ft_history()\n"
        "plt.show()\n"
        "hist = NOTEBOOK_ARTIFACTS.get('ft_history')\n"
        "if hist is not None:\n"
        "    print('Лог обучения FT (эпохи, train_loss, val_mse):')\n"
        "    show_df(hist if isinstance(hist, pd.DataFrame) else pd.DataFrame(hist))\n",
        encoding="utf-8",
    )
    # rename stage titles
    for p in CODE.glob("c34_*.py"):
        t = p.read_text(encoding="utf-8")
        t = re.sub(r"# @title stages.*", "# @title run: состояние и этапы §3–§4", t, count=1)
        t = t.replace("notebook_stages", "pipeline_stages")
        p.write_text(t, encoding="utf-8")
    for p in CODE.glob("c35_*.py"):
        t = p.read_text(encoding="utf-8")
        t = re.sub(r"# @title stages.*", "# @title run: этапы §5–§8", t, count=1)
        t = t.replace("_results_dir_unused=None", "")
        t = t.replace("results_dir=NOTEBOOK_SCRATCH", "")
        t = t.replace("results_dir=None", "")
        t = t.replace(
            "enrich_working_point_section7(NOTEBOOK_SCRATCH, selected_rows)",
            "enrich_working_point_section7(selected_rows)",
        )
        t = t.replace(
            "run_section7_auxiliary(values, labels, splits, series.anomaly,",
            "run_section7_auxiliary(values, labels, splits, series.anomaly,",
        )
        t = re.sub(
            r", _results_dir_unused=None, dry_run",
            ", dry_run",
            t,
        )
        t = t.replace("notebook_stages", "pipeline_stages")
        p.write_text(t, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())