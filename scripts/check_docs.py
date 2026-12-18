#!/usr/bin/env python3
"""Проверка русских docstrings и комментариев в src, scripts, tests и ноутбуке."""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks" / "avo_moment_anomaly_UCR.ipynb"
SCAN_DIRS = (
    ROOT / "src",
    ROOT / "scripts",
    ROOT / "tests",
)
CYR = re.compile(r"[\u0400-\u04FF]")
STOP = re.compile(
    r"(гейт|техдизайн|тз|критерий|run all|definition of done|кастомн)",
    re.IGNORECASE,
)
SKIP_FILES = frozenset({"check_docs.py"})


class Violation:
    """Одно нарушение правил документирования."""

    def __init__(self, kind: str, path: str, name: str, detail: str) -> None:
        self.kind = kind
        self.path = path
        self.name = name
        self.detail = detail

    def __str__(self) -> str:
        return f"[{self.kind}] {self.path}: {self.name} — {self.detail}"


def _has_cyrillic_doc(node: ast.AST) -> bool:
    doc = ast.get_docstring(node)
    return bool(doc and CYR.search(doc))


def _module_doc_ok(tree: ast.Module) -> bool:
    doc = ast.get_docstring(tree)
    return bool(doc and CYR.search(doc))


def _body_lines(node: ast.AST) -> list[str]:
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return []
    lines: list[str] = []
    for stmt in node.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            if isinstance(stmt.value.value, str):
                continue
        lines.append(ast.get_source_segment("", stmt) or "")
    return lines


def _count_body_source_lines(node: ast.FunctionDef | ast.AsyncFunctionDef, src: str) -> int:
    if not node.body:
        return 0
    start = node.body[0].lineno
    end = node.body[-1].end_lineno or node.body[-1].lineno
    chunk = src.splitlines()[start - 1 : end]
    n = 0
    in_doc = False
    for line in chunk:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith('"""') or stripped.startswith("'''"):
            if stripped.count('"""') >= 2 or stripped.count("'''") >= 2:
                continue
            in_doc = not in_doc
            continue
        if in_doc:
            continue
        n += 1
    return n


def _has_inner_comment(node: ast.FunctionDef | ast.AsyncFunctionDef, src: str) -> bool:
    if not node.body:
        return True
    start = node.body[0].lineno
    end = node.body[-1].end_lineno or node.body[-1].lineno
    for line in src.splitlines()[start - 1 : end]:
        s = line.strip()
        if s.startswith("#") and not s.startswith("# @title"):
            if STOP.search(s):
                return False
            return True
    return False


def scan_python(path: Path) -> list[Violation]:
    """Сканирует один .py файл."""
    out: list[Violation] = []
    if path.name in SKIP_FILES:
        return out
    src = path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(src, filename=str(path))
    except SyntaxError as exc:
        out.append(Violation("syntax", str(path), "", str(exc)))
        return out

    rel = str(path.relative_to(ROOT))
    if not _module_doc_ok(tree):
        out.append(Violation("module_doc", rel, "<module>", "нет русского модульного docstring"))

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not _has_cyrillic_doc(node):
                out.append(
                    Violation(
                        "docstring",
                        rel,
                        node.name,
                        "нет docstring с кириллицей",
                    )
                )
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                body_n = _count_body_source_lines(node, src)
                if body_n > 15 and not _has_inner_comment(node, src):
                    out.append(
                        Violation(
                            "long_fn_comment",
                            rel,
                            node.name,
                            f"тело {body_n} строк без внутреннего # комментария",
                        )
                    )
    return out


def scan_notebook() -> list[Violation]:
    """Сканирует кодовые ячейки сдаточного ноутбука."""
    out: list[Violation] = []
    if not NB_PATH.is_file():
        out.append(Violation("notebook", str(NB_PATH), "", "файл не найден"))
        return out
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    rel = str(NB_PATH.relative_to(ROOT))
    for idx, cell in enumerate(nb.get("cells", []), start=1):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        try:
            tree = ast.parse(src)
        except SyntaxError as exc:
            out.append(Violation("syntax", rel, f"cell_{idx}", str(exc)))
            continue
        comments = [
            ln.strip()
            for ln in src.splitlines()
            if ln.strip().startswith("#") and not ln.strip().startswith("# @title")
        ]
        if not comments:
            out.append(
                Violation(
                    "nb_cell_comment",
                    rel,
                    f"cell_{idx}",
                    "нет комментария кроме # @title",
                )
            )
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if not _has_cyrillic_doc(node):
                    out.append(
                        Violation(
                            "docstring",
                            rel,
                            f"cell_{idx}:{node.name}",
                            "нет docstring с кириллицей",
                        )
                    )
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    body_n = _count_body_source_lines(node, src)
                    if body_n > 15 and not _has_inner_comment(node, src):
                        out.append(
                            Violation(
                                "long_fn_comment",
                                rel,
                                f"cell_{idx}:{node.name}",
                                f"тело {body_n} строк без # комментария",
                            )
                        )
    return out


def collect_violations() -> list[Violation]:
    """Собирает все нарушения по проекту."""
    all_v: list[Violation] = []
    for base in SCAN_DIRS:
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            if path.name.startswith("."):
                continue
            all_v.extend(scan_python(path))
    all_v.extend(scan_notebook())
    return all_v


def summarize(violations: list[Violation]) -> dict[str, int]:
    """Счётчики по типам нарушений."""
    counts: dict[str, int] = {}
    for v in violations:
        counts[v.kind] = counts.get(v.kind, 0) + 1
    return counts


def main() -> int:
    """Точка входа: печать сводки и код выхода."""
    violations = collect_violations()
    counts = summarize(violations)
    print(f"Всего нарушений: {len(violations)}")
    for kind, n in sorted(counts.items()):
        print(f"  {kind}: {n}")
    if violations:
        print("--- примеры (до 40) ---")
        for v in violations[:40]:
            print(v)
        if len(violations) > 40:
            print(f"... ещё {len(violations) - 40}")
        return 1
    print("OK: документация соответствует правилам")
    return 0


if __name__ == "__main__":
    sys.exit(main())