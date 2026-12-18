#!/usr/bin/env python3
"""Экспорт ячеек автономного ноутбука в notebooks/standalone_code/*.py."""

from __future__ import annotations

import ast
import json
import re
import sys
import textwrap
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_standalone_notebook import (  # noqa: E402
    IMPORTS_CELL,
    MOMENT_COMMIT,
    OUT_SHA,
    PIP_CELL,
    _constants_cell,
    _helpers_cell_without_timing,
)
from scripts.standalone_codegen import (  # noqa: E402
    manifest_list,
    notebook_config_dict,
    strip_src_imports,
)
from scripts.standalone_markdown import S1_CONCLUSIONS, S1_INTRO, S2_CONCLUSIONS, S2_INTRO
from scripts.standalone_user_markdown import S0_TITLE

OUT_DIR = ROOT / "notebooks" / "standalone_code"
MANIFEST_JSON = ROOT / "notebooks" / "standalone_manifest.json"
MAX_LINES = 150

_SRC_IMPORT = re.compile(r"^\s*(from src\.|import src\b)")

# --- patched helpers (in-memory, без диска) ---

_PATCHED_FUNCTIONS: dict[str, str] = {
    "_write_group_csv": strip_src_imports(
        """
def _write_group_csv(results_dir, group, rows):
    '''Копит extended_* в NOTEBOOK_ARTIFACTS.'''
    NOTEBOOK_ARTIFACTS[f"extended_{group}"] = pd.DataFrame(rows)
"""
    ).strip(),
    "_log_aux_error": strip_src_imports(
        """
def _log_aux_error(results_dir, errors, group, exc):
    '''Ошибка группы auxiliary только в памяти.'''
    import traceback
    errors.append({
        "group": group,
        "error": str(exc),
        "traceback": traceback.format_exc(),
    })
"""
    ).strip(),
    "finalize_auxiliary_outputs": strip_src_imports(
        """
def finalize_auxiliary_outputs(working, extended, results_dir):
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
    ).strip(),
    "enrich_working_point_section7": strip_src_imports(
        """
def enrich_working_point_section7(results_dir, selected_rows):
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
        [wp, pd.DataFrame(extras)], ignore_index=True
    )
"""
    ).strip(),
    "flush_append": strip_src_imports(
        """
def flush_append(path=None) -> None:
    '''Копит timing_ops в NOTEBOOK_ARTIFACTS.'''
    df = dataframe()
    if df.empty:
        return
    prev = NOTEBOOK_ARTIFACTS.get("timing_ops")
    if prev is None:
        NOTEBOOK_ARTIFACTS["timing_ops"] = df.copy()
    else:
        NOTEBOOK_ARTIFACTS["timing_ops"] = pd.concat(
            [prev, df], ignore_index=True
        )
"""
    ).strip(),
    "plot_ft_history": strip_src_imports(
        """
def plot_ft_history(csv_path=None):
    '''График train_loss и val_mse из ft_history.'''
    hist = NOTEBOOK_ARTIFACTS.get("ft_history")
    if hist is None:
        print("Нет ft_history")
        return
    df = hist if isinstance(hist, pd.DataFrame) else pd.DataFrame(hist)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(df["epoch"], df["train_loss"])
    ax[1].plot(df["epoch"], df["val_mse"])
    ax[0].set_title("train_loss")
    ax[1].set_title("val_mse")
"""
    ).strip(),
}

DISK_IO_NAMES = frozenset({
    "to_csv",
    "read_csv",
    "dump",
    "write_text",
    "save",
    "savez",
    "savez_compressed",
})

MARKDOWN_TEXTS: dict[str, str] = {
    "s0_title": S0_TITLE,
    "data_intro": (
        "### Загрузка данных\n\n"
        "Автозагрузка, зеркало, повторы; ручной резерв; кэш по sha256."
    ),
    "s1_intro": S1_INTRO,
    "s1_prepare_ctx": "**§1** — `prepare_series_context`: стандартизация и splits.",
    "s1_conclusions": S1_CONCLUSIONS,
    "s2_intro": S2_INTRO,
    "s2_conclusions": S2_CONCLUSIONS,
    "s3_title": "## 3. Бейзлайны B0–B2",
    "s3_conclusions": "### Выводы по разделу 3",
    "s4_title": "## 4. Zero-shot MOMENT-large",
    "s4_conclusions": "### Выводы по разделу 4",
    "s5_title": "## 5. Fine-tuning (linear probing)",
    "s5_conclusions": "### Выводы по разделу 5",
    "s6_title": "## 6. Панель и значимость",
    "s6_conclusions": "### Выводы по разделу 6",
    "s7_title": "## 7. Расширенный анализ и рабочая точка",
    "s7_conclusions": "### Выводы по разделу 7",
    "s8_title": "## 8. Итоги, время прогона и ограничения",
    "s8_conclusions": "### Итоговые выводы и ограничения",
    "lib_intro": "**Библиотека** — вспомогательные модули протокола.",
    "runtime_intro": "**Прогон** — учёт времени (timing).",
    "runtime_helpers_intro": "**Прогон** — хелперы ноутбука.",
    "stages_intro": "**Прогон** — этапы pipeline.",
}


def _module_path(rel: str) -> Path:
    p = Path(rel)
    if p.suffix != ".py":
        p = Path(str(p) + ".py")
    if str(p).startswith("scripts/") or str(p).startswith("src/"):
        return ROOT / p
    return ROOT / "src" / p.name


def extract_defs(rel_path: str, names: list[str] | None = None) -> str:
    """AST: только перечисленные FunctionDef/ClassDef (с декораторами)."""
    path = _module_path(rel_path)
    raw = strip_src_imports(path.read_text(encoding="utf-8"))
    tree = ast.parse(raw)
    lines = raw.splitlines()
    want = set(names) if names else None
    parts: list[str] = []
    for node in tree.body:
        if not isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            continue
        if want is not None and node.name not in want:
            continue
        start = node.lineno - 1
        while start > 0 and lines[start - 1].strip().startswith("@"):
            start -= 1
        parts.append("\n".join(lines[start : node.end_lineno]))
    return "\n\n".join(parts)


def _is_disk_io_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr in DISK_IO_NAMES
    if isinstance(func, ast.Name):
        return func.id in {"open"}
    return False


def _strip_disk_io_stmts(tree: ast.Module) -> ast.Module:
    """Удаляет stmt-ы с записью на диск внутри тел функций."""

    class _Strip(ast.NodeTransformer):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> Any:
            node = self.generic_visit(node)
            new_body: list[ast.stmt] = []
            for st in node.body:
                if isinstance(st, ast.Expr) and _is_disk_io_call(st.value):
                    continue
                if isinstance(st, ast.Assign):
                    if any(
                        _is_disk_io_call(v)
                        for v in ast.walk(st)
                        if isinstance(v, ast.Call)
                    ):
                        # torch.save / json.dump присваивания
                        if any(
                            isinstance(v.func, ast.Attribute)
                            and v.func.attr in {"save", "dump", "to_csv"}
                            for v in ast.walk(st)
                            if isinstance(v, ast.Call)
                        ):
                            continue
                if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                    call = st.value
                    if isinstance(call.func, ast.Attribute):
                        if call.func.attr in {
                            "to_csv",
                            "write_text",
                            "mkdir",
                        }:
                            continue
                    if isinstance(call.func, ast.Name) and call.func.id == "open":
                        # open(..., 'w'...) — пропускаем
                        for kw in call.keywords:
                            if kw.arg == "mode" and "w" in ast.literal_eval(
                                kw.value
                            ) if isinstance(kw.value, ast.Constant) else False:
                                continue
                new_body.append(st)
            node.body = new_body
            return node

    return _Strip().visit(tree)


def _rewrite_ucr_manifest_load(text: str) -> str:
    for old in (
        'with open(MANIFEST_PATH, encoding="utf-8") as fh:\n'
        "        rows = json.load(fh)",
        'with open(UCR_MANIFEST_PATH, encoding="utf-8") as fh:\n'
        "        rows = json.load(fh)",
    ):
        text = text.replace(old, "rows = UCR_MANIFEST")
    return text


def _drop_results_dir_params(text: str) -> str:
    text = re.sub(
        r"\bresults_dir\s*=\s*[^,\n)]+",
        "results_dir=None",
        text,
    )
    return text


def _replace_torch_save(text: str) -> str:
    return re.sub(
        r"^\s*torch\.save\([^;]*\)\s*$",
        "        pass  # in-memory: no checkpoint file",
        text,
        flags=re.M,
    )


def apply_transforms(text: str) -> str:
    text = strip_src_imports(text)
    text = _rewrite_ucr_manifest_load(text)
    text = text.replace("PROJECT_ROOT", "NOTEBOOK_ROOT")
    text = text.replace("MANIFEST_PATH", "UCR_MANIFEST_PATH")
    text = text.replace("CHECKPOINTS_DIR", "CHECKPOINT_DIR")
    text = text.replace("RESULTS_DIR", "DATA_DIR")
    text = _drop_results_dir_params(text)
    text = _replace_torch_save(text)
    try:
        tree = ast.parse(text)
        tree = _strip_disk_io_stmts(tree)
        text = ast.unparse(tree)
    except SyntaxError:
        pass
    for name, replacement in _PATCHED_FUNCTIONS.items():
        text = re.sub(
            rf"^def {name}\([^)]*\):.*?(?=^def |\Z)",
            replacement + "\n\n",
            text,
            flags=re.S | re.M,
        )
    text = re.sub(r"\bNOTEBOOK_SCRATCH\b", "DATA_DIR", text)
    text = re.sub(r"\bresults_dir\b", "_results_dir_unused", text)
  # protocol checkpoint: keep read of OUT_PATH
    lines_out: list[str] = []
    for line in text.splitlines():
        if re.search(r"\.to_csv\(", line):
            continue
        if re.search(r"json\.dump\(", line):
            continue
        if re.search(r"\.write_text\(", line):
            continue
        if re.search(r"np\.save", line) or re.search(r"savez", line):
            continue
        if re.search(r"pd\.read_csv\([^)]*protocol_checkpoint", line):
            continue
        if re.search(r"pd\.read_csv\([^)]*working_point", line):
            continue
        if re.search(r"pd\.read_csv\([^)]*ft_history", line):
            continue
        lines_out.append(line)
    return "\n".join(lines_out).strip("\n")


def _line_count(text: str) -> int:
    return len(text.splitlines())


def _slug(name: str) -> str:
    s = re.sub(r"[^\w]+", "_", name.lower()).strip("_")
    return s[:40] or "cell"


def pack_modules(
    title_prefix: str,
    modules: list[dict[str, Any]],
    max_lines: int = MAX_LINES,
) -> list[dict[str, Any]]:
    """Дробит modules на несколько ячеек ≤ max_lines."""
    chunks: list[dict[str, Any]] = []
    buf_names: list[tuple[str, list[str]]] = []
    buf_lines = 0
    buf_text = ""

    def flush() -> None:
        nonlocal buf_names, buf_lines, buf_text
        if not buf_text.strip():
            return
        label = "+".join(f"{m}:{','.join(n)}" for m, n in buf_names)
        chunks.append({
            "title": f"# @title {title_prefix} — {_slug(label)}\n",
            "text": buf_text,
        })
        buf_names = []
        buf_lines = 0
        buf_text = ""

    for spec in modules:
        path = spec["path"]
        names: list[str] = spec["names"]
        piece = apply_transforms(extract_defs(path, names))
        plen = _line_count(piece)
        title_base = title_prefix
        if buf_text and buf_lines + plen + 2 > max_lines:
            flush()
        if plen > max_lines and len(names) > 1:
            for nm in names:
                sub = apply_transforms(extract_defs(path, [nm]))
                sl = _line_count(sub)
                if sl > max_lines:
                    raise ValueError(f"{path}:{nm} has {sl} lines > {max_lines}")
                if buf_text and buf_lines + sl + 2 > max_lines:
                    flush()
                if buf_text:
                    buf_text += "\n\n"
                buf_text += sub
                buf_lines = _line_count(buf_text)
                buf_names.append((Path(path).stem, [nm]))
            continue
        if plen > max_lines:
            raise ValueError(f"{path} chunk has {plen} lines > {max_lines}")
        if buf_text:
            buf_text += "\n\n"
        buf_text += piece
        buf_lines = _line_count(buf_text)
        buf_names.append((Path(path).stem, names))
    flush()
    return chunks


def _nested_funcs_source(
    outer_name: str,
    rel_path: str,
) -> dict[str, str]:
    """Имена вложенных def внутри outer_name -> исходный текст."""
    raw = _module_path(rel_path).read_text(encoding="utf-8")
    tree = ast.parse(raw)
    lines = raw.splitlines()
    out: dict[str, str] = {}
    outer: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == outer_name:
            outer = node
            break
    if outer is None:
        return out
    for st in outer.body:
        if isinstance(st, ast.FunctionDef):
            src = "\n".join(lines[st.lineno - 1 : st.end_lineno])
            out[st.name] = src
    return out


def _rename_nested_to_s7(src: str, old: str, new: str, extra_params: str) -> str:
    """Переименовывает def и добавляет параметры в сигнатуру."""
    m = re.match(
        rf"def {re.escape(old)}\(\)\s*->\s*[^:]+:",
        src,
    )
    if m:
        body = src[m.end() :]
        return f"def {new}({extra_params}) -> None:{body}"
    m = re.match(rf"def {re.escape(old)}\(\)\s*:", src)
    if m:
        body = src[m.end() :]
        return f"def {new}({extra_params}):{body}"
    return src.replace(f"def {old}(", f"def {new}({extra_params}, ", 1)


def section7_auxiliary_cells() -> list[dict[str, Any]]:
    """Разбивка section7_auxiliary / run_section7_auxiliary."""
    rel = "src/section7_auxiliary.py"
    helper_names_a = [
        "_rolling_smooth",
        "causal_mad_normalize",
        "downsample_block",
        "upsample_repeat",
        "align_scores_to_length",
        "assert_scores_match_labels",
        "discord_scores",
    ]
    helper_names_b = [
        "overlap_median_recon_scores",
        "adj_best_f1_random_median",
        "_aux_row",
        "_write_group_csv",
        "_log_aux_error",
    ]
    helpers_a = apply_transforms(extract_defs(rel, helper_names_a))
    helpers_b = apply_transforms(extract_defs(rel, helper_names_b))

    nested = _nested_funcs_source("run_section7_auxiliary", rel)
    renames = {
        "_group_period_smooth": (
            "_s7_group_period_smooth",
            "base_by_method, extended, period, test_y, evaluate_fn",
        ),
        "_group_mad_norm": (
            "_s7_group_mad_norm",
            "base_by_method, extended, values, labels, val_sl, test_y, "
            "values_syn, val_y_syn, mad_w, k_grid, device, batch_size, "
            "evaluate_fn",
        ),
        "_group_event_prf1": (
            "_s7_group_event_prf1",
            "base_by_method, extended, test_y, evaluate_fn",
        ),
        "_group_adj_random": (
            "_s7_group_adj_random",
            "base_by_method, extended, test_y, n_rand, seed",
        ),
        "_group_vus": (
            "_s7_group_vus",
            "base_by_method, extended, test_y",
        ),
        "_group_overlap_stride128": (
            "_s7_group_overlap_stride128",
            "base_by_method, extended, values, labels, val_sl, test_sl, "
            "test_y, overlap_stride, device, batch_size, evaluate_fn",
        ),
        "_group_downsample_x10": (
            "_s7_group_downsample_x10",
            "extended, values, labels, splits, test_y, model_zs, ds_factor, "
            "device, batch_size, evaluate_fn",
        ),
        "_group_discord": (
            "_s7_group_discord",
            "extended, values, labels, splits, test_sl, test_y, "
            "panel_series_ids, min_lag, max_lag, discord_ds, evaluate_fn",
        ),
    }
    hoisted: list[str] = []
    for old, (new, params) in renames.items():
        if old in nested:
            hoisted.append(
                apply_transforms(_rename_nested_to_s7(nested[old], old, new, params))
            )

    setup_src = apply_transforms(
        strip_src_imports(
            """
def _s7_aux_setup(
    config,
    values,
    labels,
    splits,
    seed,
):
    '''Параметры auxiliary и синтетический val.'''
    aux_cfg = config.get("section7_auxiliary", {})
    min_lag = int(aux_cfg.get("acf_min_lag", 10))
    max_lag = int(aux_cfg.get("acf_max_lag", 5000))
    mad_w = int(aux_cfg.get("mad_window", 10 * 512))
    k_grid = list(aux_cfg.get("mad_k_grid", [3, 5, 7, 9]))
    n_rand = int(aux_cfg.get("random_adj_n_seeds", 20))
    ds_factor = int(aux_cfg.get("downsample_factor", 10))
    discord_ds = int(aux_cfg.get("discord_downsample", 10))
    overlap_stride = int(aux_cfg.get("overlap_stride", 128))
    val_sl, test_sl = splits["val"], splits["test"]
    test_y = labels[test_sl]
    values_syn, val_y_syn = values_with_synthetic_val(values, val_sl, seed=seed)
    period = estimate_period_acf(values[splits["fit"]], min_lag, max_lag)
    return {
        "min_lag": min_lag,
        "max_lag": max_lag,
        "mad_w": mad_w,
        "k_grid": k_grid,
        "n_rand": n_rand,
        "ds_factor": ds_factor,
        "discord_ds": discord_ds,
        "overlap_stride": overlap_stride,
        "val_sl": val_sl,
        "test_sl": test_sl,
        "test_y": test_y,
        "values_syn": values_syn,
        "val_y_syn": val_y_syn,
        "period": period,
    }


def _s7_reference_baselines(
    model_zs,
    model_ft,
    values,
    labels,
    val_sl,
    test_sl,
    test_y,
    val_ds,
    test_ds,
    batch_size,
    device,
    evaluate_fn,
    working,
):
    '''Базовый SE val-max для ZS и FT.'''
    base_by_method = {}
    for method_tag, model in (
        ("MOMENT_large_zero_shot", model_zs),
        ("MOMENT_large_head_ft", model_ft),
    ):
        val_recon = reconstruct_part(
            model, val_ds, batch_size=batch_size, device=device
        )
        test_recon = reconstruct_part(
            model, test_ds, batch_size=batch_size, device=device
        )
        val_se = score_from_recon(values[val_sl], val_recon, "se")
        test_se = score_from_recon(values[test_sl], test_recon, "se")
        tau = threshold_from_val(val_se, "max")
        assert_scores_match_labels(test_se, test_y)
        base_m = evaluate_fn(test_y, test_se, tau)
        base_by_method[method_tag] = {
            "model": model,
            "val_se": val_se,
            "test_se": test_se,
            "tau": tau,
            "base_m": base_m,
        }
        row_ref = _aux_row(
            "reference_baseline_se_valmax", method_tag, base_m, tau
        )
        row_ref["metric_role"] = "baseline_se_valmax_main_protocol"
        working.append(row_ref)
        working.append(
            _aux_row(
                "top1_argmax_pm100",
                method_tag,
                {
                    "ucr_hit": base_m.get("ucr_hit", 0),
                    "adj_best_f1": base_m["adj_best_f1"],
                    "auc_pr": base_m["auc_pr"],
                },
                tau,
            )
        )
    return base_by_method
"""
        )
    )

    orchestrator = apply_transforms(
        strip_src_imports(
            """
def run_section7_auxiliary(
    values,
    labels,
    splits,
    series_anomaly,
    model_zs,
    model_ft,
    device,
    batch_size,
    config,
    panel_series_ids,
    evaluate_fn,
    results_dir=None,
    dry_run=False,
):
    '''Считает вспомогательные варианты раздела 7 и working_point.'''
    import pandas as pd

    seed = int(config.get("seed", 42))
    ctx = _s7_aux_setup(config, values, labels, splits, seed)
    working = []
    extended = {
        "period_smooth": [],
        "mad_norm": [],
        "event_prf1": [],
        "adj_random": [],
        "vus": [],
        "downsample_x10": [],
        "discord": [],
        "overlap_stride128": [],
    }
    errors = []
    failed_groups = []
    if dry_run:
        finalize_auxiliary_outputs(working, extended, results_dir)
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

    def safe_group(group, fn):
        try:
            fn()
            _write_group_csv(results_dir, group, extended[group])
        except Exception as exc:
            failed_groups.append(group)
            _log_aux_error(results_dir, errors, group, exc)
            print(f"section7_auxiliary FAILED group={group}: {exc}")

    base_by_method = _s7_reference_baselines(
        model_zs,
        model_ft,
        values,
        labels,
        val_sl,
        test_sl,
        test_y,
        val_ds,
        test_ds,
        batch_size,
        device,
        evaluate_fn,
        working,
    )

    safe_group(
        "period_smooth",
        lambda: _s7_group_period_smooth(
            base_by_method, extended, ctx["period"], test_y, evaluate_fn
        ),
    )
    safe_group(
        "mad_norm",
        lambda: _s7_group_mad_norm(
            base_by_method,
            extended,
            values,
            labels,
            val_sl,
            test_y,
            ctx["values_syn"],
            ctx["val_y_syn"],
            ctx["mad_w"],
            ctx["k_grid"],
            device,
            batch_size,
            evaluate_fn,
        ),
    )
    safe_group(
        "event_prf1",
        lambda: _s7_group_event_prf1(
            base_by_method, extended, test_y, evaluate_fn
        ),
    )
    safe_group(
        "adj_random",
        lambda: _s7_group_adj_random(
            base_by_method, extended, test_y, ctx["n_rand"], seed
        ),
    )
    safe_group(
        "vus",
        lambda: _s7_group_vus(base_by_method, extended, test_y),
    )
    safe_group(
        "overlap_stride128",
        lambda: _s7_group_overlap_stride128(
            base_by_method,
            extended,
            values,
            labels,
            val_sl,
            test_sl,
            test_y,
            ctx["overlap_stride"],
            device,
            batch_size,
            evaluate_fn,
        ),
    )
    safe_group(
        "downsample_x10",
        lambda: _s7_group_downsample_x10(
            extended,
            values,
            labels,
            splits,
            test_y,
            model_zs,
            ctx["ds_factor"],
            device,
            batch_size,
            evaluate_fn,
        ),
    )
    safe_group(
        "discord",
        lambda: _s7_group_discord(
            extended,
            values,
            labels,
            splits,
            test_sl,
            test_y,
            panel_series_ids,
            ctx["min_lag"],
            ctx["max_lag"],
            ctx["discord_ds"],
            evaluate_fn,
        ),
    )
    ext_df = finalize_auxiliary_outputs(working, extended, results_dir)
    if failed_groups:
        print("section7_auxiliary FAILED groups:", ", ".join(failed_groups))
    return {
        "working": pd.DataFrame(working),
        "extended": ext_df,
        "failed_groups": failed_groups,
        "errors": errors,
    }
"""
        )
    )

    tail = apply_transforms(
        extract_defs(
            rel,
            ["enrich_working_point_section7", "finalize_auxiliary_outputs"],
        )
    )

    cells: list[dict[str, Any]] = []
    cells.append({
        "title": "# @title lib: section7_auxiliary — helpers core\n",
        "text": helpers_a,
    })
    cells.append({
        "title": "# @title lib: section7_auxiliary — helpers recon\n",
        "text": helpers_b,
    })
    cells.append({
        "title": "# @title lib: section7_auxiliary — setup and baselines\n",
        "text": setup_src,
    })
    batch_pme = "\n\n".join(hoisted[:4])
    cells.append({
        "title": "# @title lib: section7_auxiliary — groups period mad event\n",
        "text": batch_pme,
    })
    batch_vo = "\n\n".join(hoisted[4:7])
    cells.append({
        "title": "# @title lib: section7_auxiliary — groups vus overlap downsample\n",
        "text": batch_vo,
    })
    if len(hoisted) > 7:
        cells.append({
            "title": "# @title lib: section7_auxiliary — group discord\n",
            "text": hoisted[7],
        })
    cells.append({
        "title": "# @title lib: section7_auxiliary — run orchestrator\n",
        "text": orchestrator + "\n\n" + tail,
    })
    return cells


def _all_top_level_names(rel_path: str) -> list[str]:
    raw = _module_path(rel_path).read_text(encoding="utf-8")
    tree = ast.parse(raw)
    names: list[str] = []
    for node in tree.body:
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            names.append(node.name)
    return names


def extract_preamble(rel_path: str) -> str:
    """Текст до первого def/class (константы модуля)."""
    path = _module_path(rel_path)
    raw = path.read_text(encoding="utf-8")
    tree = ast.parse(raw)
    for node in tree.body:
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            return "\n".join(raw.splitlines()[: node.lineno - 1]).strip()
    return ""


def constants_specs() -> list[dict[str, Any]]:
    """Константы в 3 ячейки (manifest/config раздувают одну ячейку)."""
    full = _constants_cell(notebook_config_dict(), manifest_list())
    m1 = "UCR_MANIFEST = json.loads('''"
    m2 = "CONFIG = json.loads('''"
    i1 = full.index(m1)
    i2 = full.index(m2)
    parts = [
        ("# @title Константы: пути и флаги\n", full[:i1].rstrip()),
        ("# @title Константы: UCR_MANIFEST\n", full[i1:i2].rstrip()),
        ("# @title Константы: CONFIG и verify\n", full[i2:].rstrip()),
    ]
    return [{"title": t, "text": b} for t, b in parts]


def _pack_paths(
    section: str,
    paths: list[str],
    exclude: dict[str, set[str]] | None = None,
) -> list[dict[str, Any]]:
    ex = exclude or {}
    modules = []
    for path in paths:
        names = _all_top_level_names(path)
        skip = ex.get(path, set())
        names = [n for n in names if n not in skip]
        if names:
            modules.append({"path": path, "names": names})
    if not modules:
        return []
    return pack_modules(section, modules)


def _module_chunks(
    section: str,
    path: str,
    exclude: set[str] | None = None,
) -> list[dict[str, Any]]:
    names = _all_top_level_names(path)
    if exclude:
        names = [n for n in names if n not in exclude]
    if not names:
        return []
    return pack_modules(
        section,
        [{"path": path, "names": names}],
    )


def build_cell_manifest() -> list[dict[str, Any]]:
    """Порядок markdown и code-спецификаций для экспорта."""
    order: list[dict[str, Any]] = []

    def md(key: str) -> None:
        order.append({"kind": "md", "key": key})

    def code(spec: dict[str, Any]) -> None:
        order.append({"kind": "code", **spec})

    md("s0_title")
    code({"title": "# @title Установка зависимостей\n", "inline": "pip"})
    code({"title": "# @title Импорты\n", "inline": "imports"})
    for spec in constants_specs():
        order.append({"kind": "code", **spec})

    md("data_intro")
    code({
        "title": "# @title data\n",
        "inline": "scripts/standalone_data_cell.py",
    })

    md("s1_intro")
    for c in _pack_paths(
        "§1",
        [
            "src/repro.py",
            "src/preprocess.py",
            "src/series_period.py",
            "src/ucr.py",
            "src/pipeline_main.py",
            "src/notebook_viz.py",
        ],
        exclude={
            "src/pipeline_main.py": {"run_baselines_main"},
            "src/notebook_viz.py": {"plot_ft_history"},
        },
    ):
        order.append({"kind": "code", **c})
    code({
        "title": "# @title §1: EDA таблицы и график 198\n",
        "inline": textwrap.dedent(
            """\
            show_df(eda_panel_summary_table(), 'Сводка')
            show_df(eda_data_quality_table(), 'Качество')
            ctx = prepare_series_context(198, main_series=True)
            plot_series_198_splits(ctx['values'], ctx['labels'], ctx['series'].anomaly)
            plt.show()"""
        ),
    })
    md("s1_conclusions")

    md("s2_intro")
    for c in _pack_paths("§2", [
        "src/windows.py",
        "src/scores.py",
        "src/event_metrics.py",
        "src/metrics.py",
        "src/synthetic.py",
        "src/moment_model.py",
        "src/protocol_checkpoint.py",
    ]):
        order.append({"kind": "code", **c})
    code({
        "title": "# @title §2: контрольная точка\n",
        "inline": textwrap.dedent(
            """\
            control_randomness(CONFIG['seed'])
            df_proto = run_protocol_checkpoints(
                "large", DEVICE, 32, int(CONFIG["seed"]), dry_run=DRY_RUN,
            )
            show_df(df_proto)"""
        ),
    })
    code({
        "title": "# @title §2: формы окон\n",
        "inline": "show_df(window_tensor_summary_198())",
    })
    md("s2_conclusions")

    md("lib_intro")
    for c in _pack_paths("lib", [
        "src/baselines.py",
        "src/extended_compare.py",
        "src/moment_interleaved.py",
        "src/statistics.py",
        "src/section7.py",
    ]):
        order.append({"kind": "code", **c})
    for c in section7_auxiliary_cells():
        order.append({"kind": "code", **c})

    md("runtime_intro")
    code({
        "title": "# @title runtime: timing\n",
        "modules": [{"path": "src/timing.py", "names": _all_top_level_names("src/timing.py")}],
    })
    md("runtime_helpers_intro")
    code({
        "title": "# @title runtime: helpers\n",
        "inline": "helpers",
    })
    md("stages_intro")
    code({
        "title": "# @title stages\n",
        "inline": "pack:scripts/notebook_stages.py",
    })

    md("s3_title")
    code({
        "title": "# @title §3: прогон бейзлайнов\n",
        "inline": "nb_run_configure(CONFIG, DRY_RUN)\nnb_stage3_baselines()",
    })
    code({
        "title": "# @title §3: таблицы\n",
        "inline": textwrap.dedent(
            """\
            show_df(NOTEBOOK_ARTIFACTS["metrics_main"])
            show_df(NOTEBOOK_ARTIFACTS["bb_selection_val"], "BB val")"""
        ),
    })
    code({
        "title": "# @title §3: скор BB на test\n",
        "inline": textwrap.dedent(
            """\
            ctx = NB_RUN.ctx
            bb = NB_RUN.bb
            scores = compute_baseline_scores(bb, ctx["values"], ctx["splits"]["fit"])
            tau = threshold_from_val(scores[ctx["splits"]["val"]], "max")
            plot_baseline_scores_test(
                ctx['values'], scores[ctx['splits']['test']],
                ctx['splits']['test'], ctx['series'].anomaly, tau, bb,
            )
            plt.show()"""
        ),
    })
    md("s3_conclusions")

    md("s4_title")
    code({"title": "# @title §4: zero-shot метрики\n", "inline": "nb_stage4_moment_zs()"})
    code({
        "title": "# @title §4: строка ZS\n",
        "inline": textwrap.dedent(
            """\
            m = NOTEBOOK_ARTIFACTS["metrics_main"]
            show_df(m[m["method"]=="MOMENT_large_zero_shot"])"""
        ),
    })
    code({
        "title": "# @title §4: панели реконструкции ZS\n",
        "inline": textwrap.dedent(
            """\
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            ctx = NB_RUN.ctx
            a0, _ = ctx["series"].anomaly
            starts = [a0 - 1024, a0 - 256, a0, a0 + 256]
            plot_reconstruction_windows(
                NB_RUN.model_zs, ctx['values'], ctx['labels'],
                ctx['splits']['test'], DEVICE, starts,
            )
            plt.show()"""
        ),
    })
    md("s4_conclusions")

    md("s5_title")
    code({"title": "# @title §5: fine-tune\n", "inline": "nb_stage5_moment_ft()"})
    code({
        "title": "# @title §5: кривые FT\n",
        "inline": "plot_ft_history()\nplt.show()",
    })
    code({
        "title": "# @title §5: ZS vs FT\n",
        "inline": textwrap.dedent(
            """\
            mm = NOTEBOOK_ARTIFACTS["metrics_main"]
            show_df(mm[mm["method"].str.contains("MOMENT")])"""
        ),
    })
    code({
        "title": "# @title §5: скор FT на test\n",
        "inline": textwrap.dedent(
            """\
            ctx = NB_RUN.ctx
            sc = NOTEBOOK_ARTIFACTS['moment_test_scores_198']
            plot_moment_scores_test(
                ctx['values'], sc['ft_se'], ctx['splits']['test'],
                ctx['labels'], ctx['series'].anomaly, float(sc['tau_ft']),
                'FT SE',
            )
            plt.show()"""
        ),
    })
    md("s5_conclusions")

    md("s6_title")
    code({
        "title": "# @title §6: панель и Holm\n",
        "inline": "nb_stage6_panel()",
    })
    code({
        "title": "# @title §6: таблицы и график\n",
        "inline": textwrap.dedent(
            """\
            show_df(NOTEBOOK_ARTIFACTS["metrics_panel"])
            show_df(NOTEBOOK_ARTIFACTS["significance"])
            show_df(NOTEBOOK_ARTIFACTS["sensitivity_loo"])
            plot_panel_aucpr_bars(NOTEBOOK_ARTIFACTS['metrics_panel'])
            plt.show()"""
        ),
    })
    md("s6_conclusions")

    md("s7_title")
    code({
        "title": "# @title §7: extended и auxiliary\n",
        "inline": "nb_stage7_extended()",
    })
    code({
        "title": "# @title §7: сетка и working point\n",
        "inline": textwrap.dedent(
            """\
            keys = ("extended_selected", "working_point", "extended_auxiliary")
            for k in keys:
                if k in NOTEBOOK_ARTIFACTS:
                    show_df(NOTEBOOK_ARTIFACTS[k], k)"""
        ),
    })
    code({
        "title": "# @title §7: группы extended_*\n",
        "inline": textwrap.dedent(
            """\
            skip = {
                "extended_selected", "extended_auxiliary",
                "extended_score_threshold",
            }
            for k, v in NOTEBOOK_ARTIFACTS.items():
                if not k.startswith("extended_") or k in skip:
                    continue
                print(k)
                show_df(v)"""
        ),
    })
    md("s7_conclusions")

    md("s8_title")
    code({
        "title": "# @title §8: время и config_sha256\n",
        "inline": textwrap.dedent(
            """\
            nb_stage8_finalize()
            print(json.dumps(NOTEBOOK_ARTIFACTS['run_budget_summary'], indent=2))
            sha_end = NOTEBOOK_ARTIFACTS["run_manifest"]["config_sha256"]
            print("config_sha256 (конец):", sha_end)"""
        ),
    })
    md("s8_conclusions")
    return order


def resolve_code(spec: dict[str, Any]) -> str:
    """Собирает текст одной code-ячейки из spec."""
    if "text" in spec:
        body = spec["text"]
    elif "modules" in spec:
        parts = []
        for m in spec["modules"]:
            parts.append(
                apply_transforms(extract_defs(m["path"], m["names"]))
            )
        body = "\n\n".join(parts)
    elif "inline" in spec:
        key = spec["inline"]
        if key == "pip":
            body = PIP_CELL.strip()
        elif key == "imports":
            body = textwrap.dedent(IMPORTS_CELL).strip()
        elif key == "constants":
            body = _constants_cell(
                notebook_config_dict(),
                manifest_list(),
            ).strip()
        elif key == "helpers":
            body = apply_transforms(_helpers_cell_without_timing())
        elif key.endswith(".py"):
            path = ROOT / key if not key.startswith("scripts/") else ROOT / key
            raw = path.read_text(encoding="utf-8")
            if key == "scripts/standalone_data_cell.py":
                lines = raw.splitlines()
                while lines and lines[0].startswith("#"):
                    lines.pop(0)
                raw = "\n".join(lines)
                raw = apply_transforms(raw)
                from scripts.standalone_codegen import iter_text_chunks

                chunks = iter_text_chunks(raw, "data", MAX_LINES)
                idx = spec.get("_data_chunk", 0)
                _, chunk_body = chunks[idx]
                body = apply_transforms(chunk_body)
            elif key == "scripts/notebook_stages.py":
                body = apply_transforms(
                    strip_src_imports(
                        (ROOT / "scripts" / "notebook_stages.py").read_text(
                            encoding="utf-8"
                        )
                    )
                )
                from scripts.standalone_codegen import iter_text_chunks

                chunks = iter_text_chunks(body, "stages", MAX_LINES)
                idx = spec.get("_stages_chunk", 0)
                _, chunk_body = chunks[idx]
                body = chunk_body
            else:
                body = apply_transforms(strip_src_imports(raw))
        else:
            body = key
    else:
        raise ValueError(spec)

    title = spec.get("title", "# @title\n")
    if not title.endswith("\n"):
        title += "\n"
    return title + body


def expand_manifest(order: list[dict[str, Any]]) -> tuple[list[dict], list[dict]]:
    """Разворачивает data/stages chunks; возвращает cells и manifest entries."""
    manifest_entries: list[dict[str, Any]] = []
    code_specs: list[dict[str, Any]] = []

    for entry in order:
        if entry["kind"] == "md":
            manifest_entries.append({"markdown": entry["key"]})
            continue
        spec = {k: v for k, v in entry.items() if k != "kind"}
        if spec.get("inline") == "scripts/standalone_data_cell.py":
            from scripts.standalone_codegen import iter_text_chunks

            raw_path = ROOT / "scripts" / "standalone_data_cell.py"
            lines = raw_path.read_text(encoding="utf-8").splitlines()
            while lines and lines[0].startswith("#"):
                lines.pop(0)
            raw = apply_transforms("\n".join(lines))
            chunks = iter_text_chunks(raw, "data", MAX_LINES)
            for idx, (part_title, chunk_body) in enumerate(chunks):
                sub = dict(spec)
                sub["_data_chunk"] = idx
                sub["title"] = f"# @title data: {part_title[:45]}\n"
                if idx == len(chunks) - 1:
                    chunk_body = (
                        chunk_body
                        + "\n\nDATA_STATUS = ensure_dataset_files(\n"
                        "    force_manual=FORCE_MANUAL_DATA,\n"
                        "    simulate_skip_network=SKIP_NETWORK,\n"
                        ")\n"
                    )
                sub["text"] = apply_transforms(chunk_body)
                code_specs.append(sub)
            continue
        if spec.get("inline") == "scripts/notebook_stages.py":
            from scripts.standalone_codegen import iter_text_chunks

            stages = apply_transforms(
                strip_src_imports(
                    (ROOT / "scripts" / "notebook_stages.py").read_text(
                        encoding="utf-8"
                    )
                )
            )
            chunks = iter_text_chunks(stages, "stages", MAX_LINES)
            for idx, (part_title, chunk_body) in enumerate(chunks):
                sub = dict(spec)
                sub["_stages_chunk"] = idx
                sub["title"] = f"# @title stages: {part_title[:40]}\n"
                sub["text"] = chunk_body
                code_specs.append(sub)
            continue
        if "text" in spec and _line_count(spec["text"]) > MAX_LINES:
            raise ValueError(f"cell too long: {spec.get('title')}")
        if "modules" in spec:
            packed = pack_modules(
                spec["title"].split("\n", 1)[0].replace("# @title ", ""),
                spec["modules"],
            )
            for p in packed:
                code_specs.append(p)
            continue
        code_specs.append(spec)

    for spec in code_specs:
        manifest_entries.append({"code": None})  # placeholder
    return code_specs, manifest_entries


def export_all() -> dict[str, Any]:
    order = build_cell_manifest()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("*.py"):
        old.unlink()

    manifest_out: list[dict[str, Any]] = []
    code_index = 0
    over_limit: list[tuple[str, int]] = []

    idx = 0
    while idx < len(order):
        entry = order[idx]
        if entry["kind"] == "md":
            manifest_out.append({"markdown": entry["key"]})
            idx += 1
            continue

        spec = {k: v for k, v in entry.items() if k != "kind"}
        specs_batch: list[dict[str, Any]] = []

        if spec.get("inline") == "scripts/standalone_data_cell.py":
            lines = (
                ROOT / "scripts" / "standalone_data_cell.py"
            ).read_text(encoding="utf-8").splitlines()
            while lines and lines[0].startswith("#"):
                lines.pop(0)
            data_mods = [{
                "path": "scripts/standalone_data_cell.py",
                "names": _all_top_level_names("scripts/standalone_data_cell.py"),
            }]
            preamble = apply_transforms(
                extract_preamble("scripts/standalone_data_cell.py")
            )
            packed = pack_modules("data", data_mods, max_lines=125)
            if preamble:
                pre_spec = {
                    "title": "# @title data: URLs и константы загрузки\n",
                    "text": preamble,
                }
                specs_batch.append(pre_spec)
            for cidx, pc in enumerate(packed):
                sub = dict(spec)
                sub["title"] = pc["title"]
                sub["text"] = pc["text"]
                if cidx == len(packed) - 1:
                    sub["text"] = (
                        sub["text"]
                        + "\n\nDATA_STATUS = ensure_dataset_files(\n"
                        "    force_manual=FORCE_MANUAL_DATA,\n"
                        "    simulate_skip_network=SKIP_NETWORK,\n"
                        ")\n"
                    )
                specs_batch.append(sub)
            idx += 1
        elif str(spec.get("inline", "")).startswith("pack:"):
            rel = spec["inline"].split(":", 1)[1]
            specs_batch = pack_modules(
                "stages",
                [{"path": rel, "names": _all_top_level_names(rel)}],
            )
            idx += 1
        elif "modules" in spec:
            title_prefix = spec["title"].split("\n", 1)[0].replace("# @title ", "")
            specs_batch = pack_modules(title_prefix, spec["modules"])
            idx += 1
        elif "text" in spec:
            specs_batch = [spec]
            idx += 1
        else:
            specs_batch = [spec]
            idx += 1

        for sub in specs_batch:
            text = resolve_code(sub)
            n = _line_count(text)
            fname = f"c{code_index:02d}_{_slug(sub.get('title', 'cell'))}.py"
            if n > MAX_LINES:
                over_limit.append((fname, n))
            (OUT_DIR / fname).write_text(text + "\n", encoding="utf-8")
            manifest_out.append({"code": fname})
            code_index += 1

    manifest_doc = {
        "markdown_texts": MARKDOWN_TEXTS,
        "cells": manifest_out,
        "code_cell_count": code_index,
    }
    MANIFEST_JSON.write_text(
        json.dumps(manifest_doc, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    max_lines = 0
    max_file = ""
    for p in OUT_DIR.glob("*.py"):
        lc = _line_count(p.read_text(encoding="utf-8"))
        if lc > max_lines:
            max_lines = lc
            max_file = p.name
    return {
        "files": sorted(p.name for p in OUT_DIR.glob("*.py")),
        "code_count": code_index,
        "max_lines": max_lines,
        "max_file": max_file,
        "over_150": over_limit,
    }


def main() -> int:
    stats = export_all()
    print("code files:", stats["code_count"])
    print("max lines:", stats["max_lines"], "in", stats["max_file"])
    if stats["over_150"]:
        print("OVER 150:")
        for name, n in stats["over_150"]:
            print(f"  {name}: {n}")
    print("paths:")
    print(" ", OUT_DIR)
    print(" ", MANIFEST_JSON)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())