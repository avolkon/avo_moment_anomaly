#!/usr/bin/env python3
"""Проверка сдаточного ноутбука перед коммитом."""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks" / "avo_moment_anomaly_UCR.ipynb"

STOP_WORDS = re.compile(
    r"(гейт|техдизайн|тз|критерий|run all|definition of done|→|кастомн)",
    re.IGNORECASE,
)


def main() -> int:
    # Участок: основная логика скрипта (1).
    """Проверяет структуру ноутбука, @title, импорты и demo-графики CPU."""
    # Начало кода функции main.
    if not NB_PATH.is_file():
        print("Нет файла", NB_PATH)
        return 1
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    # Метаданные Colab: nbformat 4 и ускоритель GPU.
    meta = nb.get("metadata", {})
    if meta.get("accelerator") != "GPU":
        print("FAIL: metadata.accelerator must be GPU")
        return 1

    # Участок: основная логика скрипта (2).
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    if not code_cells:
        print("FAIL: нет кодовых ячеек")
        return 1
    first = code_cells[0]
    src0 = "".join(first["source"])
    if not src0.strip().startswith("# @title"):
        print("FAIL: первая кодовая ячейка без # @title")
        return 1
    if "import " not in src0 or "from src." not in src0:
        print("FAIL: импорты должны быть в первой кодовой ячейке")
        return 1

    # Кодовые ячейки после setup: только @title, без повторных import.
    for i, cell in enumerate(code_cells[1:], start=2):
        src = "".join(cell["source"])
        if not src.strip().startswith("# @title"):
            print(f"FAIL: кодовая ячейка {i} без # @title")
            return 1
        if re.search(r"^\s*(import |from )", src, re.MULTILINE):
            print(f"FAIL: запрещённый import в кодовой ячейке {i}")
            return 1
        try:
            ast.parse(src)
        except SyntaxError as exc:
            print(f"FAIL: синтаксис ячейки {i}: {exc}")
            return 1

    # Запрещённые стоп-слова в markdown (техжаргон вне протокола).
    for cell in nb["cells"]:
        if cell["cell_type"] != "markdown":
            continue
        text = "".join(cell["source"])
        if STOP_WORDS.search(text):
            print("FAIL: стоп-слово в markdown:", text[:120])
            return 1

    # Вложенные def/class в ячейках должны иметь docstring (как в setup).
    for cell in code_cells:
        src = "".join(cell["source"])
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                if ast.get_docstring(node) is None:
                    print(f"FAIL: нет русского docstring у {node.name}")
                    return 1

    sys.path.insert(0, str(ROOT))
    from src.notebook_viz import notebook_demo_plots_cpu

    notebook_demo_plots_cpu()

    import subprocess

    # Участок: основная логика скрипта (3).
    check_docs = ROOT / "scripts" / "check_docs.py"
    rc = subprocess.run(
        [sys.executable, str(check_docs)],
        cwd=ROOT,
        check=False,
    )
    if rc.returncode != 0:
        print("FAIL: check_docs.py")
        return rc.returncode

    density = ROOT / "scripts" / "comment_density.py"
    rc = subprocess.run(
        [sys.executable, str(density)],
        cwd=ROOT,
        check=False,
    )
    if rc.returncode != 0:
        print("FAIL: comment_density.py")
        return rc.returncode

    n_cells = len(nb["cells"])
    print("OK: notebook validate, cells:", n_cells, "code:", len(code_cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
