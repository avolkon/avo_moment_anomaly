"""Утилиты сборки автономного ноутбука: склейка src без import src."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_SRC_IMPORT = re.compile(r"^\s*(from src\.|import src\b)")


def strip_src_imports(text: str) -> str:
    """Удаляет импорты пакета src — код живёт в одном пространстве имён."""
    import ast

    try:
        tree = ast.parse(text)
    except SyntaxError:
        out: list[str] = []
        for line in text.splitlines():
            if _SRC_IMPORT.match(line):
                continue
            out.append(line)
        return "\n".join(out)
    lines = text.splitlines(keepends=True)
    drop: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            bad = any(
                alias.name == "src" or alias.name.startswith("src.")
                for alias in node.names
            )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            bad = mod == "src" or mod.startswith("src.")
        else:
            continue
        if bad:
            for idx in range(node.lineno - 1, node.end_lineno):
                drop.add(idx)
    return "".join(
        line for i, line in enumerate(lines) if i not in drop
    ).rstrip("\n")


def patch_paths(text: str) -> str:
    """Подменяет пути репозитория на константы ноутбука."""
    repl = [
        ("PROJECT_ROOT", "NOTEBOOK_ROOT"),
        ("MANIFEST_PATH", "UCR_MANIFEST_PATH"),
        ("UCR_DIR", "UCR_DATA_DIR"),
        ("RESULTS_DIR", "NOTEBOOK_SCRATCH"),
        ("CHECKPOINTS_DIR", "CHECKPOINT_DIR"),
        ("OUT_PATH", "MOMENT_OUT_PATH"),
    ]
    for old, new in repl:
        text = text.replace(old, new)
    return text


def load_src(name: str) -> str:
    """Читает src/<name>.py и готовит текст для ячейки ноутбука."""
    path = ROOT / "src" / (name if name.endswith(".py") else f"{name}.py")
    text = path.read_text(encoding="utf-8")
    text = strip_src_imports(text)
    text = patch_paths(text)
    if name.replace(".py", "") == "ucr":
        for old in (
            'with open(MANIFEST_PATH, encoding="utf-8") as fh:\n'
            "        rows = json.load(fh)",
            'with open(UCR_MANIFEST_PATH, encoding="utf-8") as fh:\n'
            "        rows = json.load(fh)",
        ):
            text = text.replace(old, "rows = UCR_MANIFEST")
    return text


def bundle_block(names: list[str]) -> str:
    """Склеивает несколько модулей в один блок кода."""
    parts = [f"# --- модуль {n} ---\n{load_src(n)}" for n in names]
    return "\n\n".join(parts)


def notebook_config_dict() -> dict:
    """Конфиг прогона как в results/run_config.json (параметры протокола)."""
    cfg_path = ROOT / "results" / "run_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    return cfg


def manifest_list() -> list[dict]:
    """Манифест восьми рядов UCR для константы в ноутбуке."""
    return json.loads(
        (ROOT / "data" / "ucr_selected_manifest.json").read_text(encoding="utf-8")
    )


def extract_definitions(module_name: str, names: list[str]) -> str:
    """Вырезает перечисленные функции/классы из модуля."""
    import ast

    path = ROOT / "src" / (
        module_name if module_name.endswith(".py") else f"{module_name}.py"
    )
    raw = path.read_text(encoding="utf-8")
    tree = ast.parse(raw)
    lines = raw.splitlines()
    want = set(names)
    parts: list[str] = []
    for node in tree.body:
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ) and node.name in want:
            parts.append("\n".join(lines[node.lineno - 1 : node.end_lineno]))
    return "\n\n".join(parts)


def iter_src_chunks(
    module_name: str,
    max_lines: int = 120,
) -> list[tuple[str, str]]:
    """Делит модуль на ячейки ≤ max_lines по функциям и классам."""
    import ast

    text = load_src(module_name)
    tree = ast.parse(text)
    lines = text.splitlines()
    units: list[tuple[str, int, int]] = []
    for node in tree.body:
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            name = node.name
            start = node.lineno - 1
            while start > 0 and lines[start - 1].strip().startswith("@"):
                start -= 1
            end = node.end_lineno
            units.append((name, start, end))
    if not units:
        return [(module_name, text)]
    preamble = "\n".join(lines[: units[0][1]])
    chunks: list[tuple[str, list[str]]] = []
    for name, start, end in units:
        body_lines = lines[start:end]
        chunks.append((name, body_lines))
    header = f"# фрагмент {module_name}.py\n"
    out: list[tuple[str, str]] = []
    for idx, (t, code_lines) in enumerate(chunks):
        code = "\n".join(code_lines)
        if preamble.strip():
            code = preamble + "\n\n" + code
        out.append((t, header + code))
    return out


def iter_text_chunks(
    text: str,
    label: str,
    max_lines: int = 120,
) -> list[tuple[str, str]]:
    """Делит произвольный Python-текст на ячейки (как iter_src_chunks)."""
    import ast

    tree = ast.parse(text)
    lines = text.splitlines()
    units: list[tuple[str, int, int]] = []
    for node in tree.body:
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            start = node.lineno - 1
            while start > 0 and lines[start - 1].strip().startswith("@"):
                start -= 1
            units.append((node.name, start, node.end_lineno))
    if not units:
        return [(label, text)]
    preamble = "\n".join(lines[: units[0][1]])
    chunks: list[tuple[str, list[str]]] = []
    for name, start, end in units:
        body_lines = lines[start:end]
        chunks.append((name, body_lines))
    header = f"# фрагмент {label}\n"
    out: list[tuple[str, str]] = []
    for idx, (t, code_lines) in enumerate(chunks):
        code = "\n".join(code_lines)
        if preamble.strip():
            code = preamble + "\n\n" + code
        out.append((t, header + code))
    return out