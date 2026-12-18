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
# Сдаточный ноутбук: единственный файл, который читает validate перед merge.

STOP_WORDS = re.compile(
    r"(гейт|техдизайн|тз|критерий|run all|definition of done|→|кастомн)",
    re.IGNORECASE,
)

# comment_density выполняет проверки при import; check_docs — отдельный gate.
_SKIP_SCRIPT_IMPORT_CHECK = frozenset(
    {"comment_density.py", "check_docs.py"}
)


def _src_import_after_sys_path(path: Path) -> bool:
    """True, если первый import src идёт после вставки корня в sys.path."""
    lines = path.read_text(encoding="utf-8").splitlines()
    insert_at: int | None = None
    src_at: int | None = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        # Первая вставка корня и первый import src (по тексту строки).
        if insert_at is None and "sys.path.insert" in stripped:
            insert_at = i
        if src_at is None and (
            stripped.startswith("from src.")
            or stripped.startswith("import src")
        ):
            src_at = i
    if src_at is None:
        # Скрипты без src (генераторы) не требуют вставки sys.path.
        return True
    return insert_at is not None and insert_at < src_at


def verify_scripts_import_without_pythonpath() -> int:
    """Каждый scripts/*.py импортируется из корня без PYTHONPATH."""
    import os
    import subprocess

    scripts_dir = ROOT / "scripts"
    failed: list[str] = []
    snip = (
        "import runpy, sys\n"
        "runpy.run_path(sys.argv[1], run_name='__script_import_check__')\n"
    )
    for path in sorted(scripts_dir.glob("*.py")):
        if path.name in _SKIP_SCRIPT_IMPORT_CHECK:
            continue
        if path.name.startswith("_") or path.name == "__init__.py":
            continue
        if not _src_import_after_sys_path(path):
            failed.append(f"{path.name}: src import до sys.path.insert")
            continue
        # Чистое окружение Colab: PYTHONPATH не задан, cwd = корень репо.
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        # runpy без __main__: только top-level импорты, без полного прогона.
        rc = subprocess.run(
            [sys.executable, "-c", snip, str(path)],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        # rc!=0: часто ModuleNotFoundError src без sys.path.insert.
        if rc.returncode != 0:
            failed.append(
                f"{path.name}: rc={rc.returncode}\n{rc.stderr[:400]}"
            )
    if failed:
        print("FAIL: scripts без PYTHONPATH:")
        for line in failed:
            print(line)
        return 1
    print("OK: scripts import без PYTHONPATH")
    return 0


def main() -> int:
    """Проверяет структуру ноутбука, @title, импорты и demo-графики CPU."""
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
    # После setup импорты запрещены: весь пакет src уже в первой ячейке.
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

    # Регрессия Colab: cli-скрипты вставляют корень в sys.path сами.
    rc_scripts = verify_scripts_import_without_pythonpath()
    if rc_scripts != 0:
        return rc_scripts

    check_docs = ROOT / "scripts" / "check_docs.py"
    rc = subprocess.run(
        [sys.executable, str(check_docs)],
        cwd=ROOT,
        check=False,
    )
    if rc.returncode != 0:
        print("FAIL: check_docs.py")
        return rc.returncode

    # Метрика плотности комментариев — отдельный gate перед merge.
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
