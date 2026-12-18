#!/usr/bin/env python3
"""Приёмочная статическая проверка сдаточного ipynb-ноутбука.

Запуск:
    python3 check_notebook.py ноутбук.ipynb [--reference эталон.ipynb]
        [--src src/] [--json отчёт.json] [--max-cell-lines 60]

Код возврата:
    0 — ошибок уровня FAIL нет (WARN допустимы);
    1 — есть хотя бы одна ошибка FAIL;
    2 — проверка невозможна (нет файла, битый ipynb, нет pyflakes).

Зависимости: стандартная библиотека и pyflakes (для неопределённых имён).
Длину строк считаем сами. Если pyflakes не установлен, скрипт завершается
с ошибкой и кодом 2, а не печатает OK.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

try:
    from pyflakes import api as pyflakes_api
    from pyflakes import messages as pyflakes_messages
except ImportError:  # pragma: no cover - зависит от окружения
    pyflakes_api = None

MAX_LINE = 79
DEFAULT_MAX_CELL_LINES = 60
MAX_CODE_CELLS = 90

# Пакеты, которые уже предустановлены в Colab: их нельзя переустанавливать
# с закреплённой версией, иначе pip качает гигабайты и ломает окружение.
COLAB_PREINSTALLED = {
    "torch", "numpy", "pandas", "scikit-learn", "sklearn", "scipy",
    "matplotlib", "seaborn", "tqdm", "transformers", "huggingface-hub",
    "huggingface_hub",
}
# Флаги пробного/быстрого режима.
DRY_FLAG_RE = re.compile(r"(DRY_?RUN|SMOKE|FAST_?RUN|DEBUG|TRIAL_?RUN)", re.I)
TRUTHY = {"1", "true", "yes", "on"}
NOQA_FILE_RE = re.compile(r"#\s*flake8\s*:\s*noqa", re.I)
NOQA_LINE_RE = re.compile(r"#\s*noqa\b[^#]*", re.I)
TITLE_RE = re.compile(r"^\s*#\s*@title\b")
MAGIC_RE = re.compile(r"^\s*[!%]")
VERSION_RE = re.compile(
    r"__version__|python_version|version\(\s*['\"]|print_versions|"
    r"collect_versions",
)
RETURNS_DOC_RE = re.compile(
    r"(Возвращает|Returns?\b|Результат\s*:)", re.I,
)


@dataclass
class Finding:
    """Одно замечание проверки."""

    level: str
    cell: int | None
    rule: str
    message: str


@dataclass
class Report:
    """Накопитель замечаний."""

    items: list[Finding] = field(default_factory=list)

    def add(self, level: str, cell: int | None, rule: str, message: str):
        """Добавляет замечание уровня FAIL или WARN."""
        self.items.append(Finding(level, cell, rule, message))

    def count(self, level: str) -> int:
        """Считает замечания заданного уровня."""
        return sum(1 for f in self.items if f.level == level)


@dataclass
class CodeCell:
    """Кодовая ячейка с разобранным AST (если разбор удался)."""

    index: int
    source: str
    tree: ast.Module | None
    outputs: list

    @property
    def lines(self) -> list[str]:
        """Строки исходника ячейки."""
        return self.source.splitlines()


def load_notebook(path: Path) -> dict:
    """Читает ipynb и проверяет, что в нём есть список ячеек."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("cells"), list):
        raise ValueError(f"{path}: это не ipynb (нет списка cells)")
    return data


def cell_source(cell: dict) -> str:
    """Возвращает исходник ячейки одной строкой."""
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else str(src)


def strip_magics(source: str) -> str:
    """Заменяет строки !pip, %magic и !cmd на pass, сохраняя нумерацию."""
    out = []
    for line in source.splitlines():
        out.append("pass" if MAGIC_RE.match(line) else line)
    return "\n".join(out) + "\n"


def parse_cell(index: int, cell: dict) -> CodeCell:
    """Разбирает кодовую ячейку; при синтаксической ошибке tree=None."""
    source = cell_source(cell)
    try:
        tree = ast.parse(strip_magics(source))
    except SyntaxError:
        tree = None
    return CodeCell(index, source, tree, cell.get("outputs", []) or [])


def is_install_cell(cc: CodeCell) -> bool:
    """Ячейка установки: pip install, в том числе через subprocess."""
    if re.search(r"\bpip\s+install\b", cc.source):
        return True
    return bool(re.search(r"['\"]pip['\"]\s*,\s*['\"]install['\"]",
                          cc.source))


# ---------------------------------------------------------------- правила

def check_titles(code: list[CodeCell], rep: Report) -> None:
    """Ровно одна строка # @title, и она первая."""
    for cc in code:
        lines = cc.lines
        n = sum(1 for line in lines if TITLE_RE.match(line))
        if n == 0:
            rep.add("FAIL", cc.index, "at_title", "нет строки # @title")
            continue
        if n > 1:
            rep.add("FAIL", cc.index, "at_title",
                    f"строка # @title встречается {n} раза, нужна одна")
        first = lines[0] if lines else ""
        if not TITLE_RE.match(first):
            rep.add("FAIL", cc.index, "at_title",
                    "# @title не является первой строкой ячейки")
        m = TITLE_RE.match(first) or TITLE_RE.match(
            next((x for x in lines if TITLE_RE.match(x)), ""))
        title = re.sub(r"^\s*#\s*@title\s*", "", first if m else "")
        if re.match(r"(?i)\s*(lib|runtime|run)\b", title):
            rep.add("WARN", cc.index, "at_title_text",
                    f"служебный или склеенный заголовок: {title[:60]!r}")


def imported_names(node: ast.AST) -> list[str]:
    """Имена, которые связывает оператор import/from."""
    names = []
    for alias in getattr(node, "names", []):
        names.append(alias.asname or alias.name.split(".")[0])
    return names


def check_imports(code: list[CodeCell], rep: Report) -> int | None:
    """Импорты: одна ячейка, без заглушек, по одному в строке.

    Возвращает индекс ячейки импортов.
    """
    if not code:
        return None
    start = 1 if is_install_cell(code[0]) else 0
    if len(code) <= start:
        return None
    import_cell = code[start].index

    for cc in code:
        if cc.tree is None:
            rep.add("FAIL", cc.index, "syntax",
                    "ячейка не разбирается как Python")
            continue
        for node in ast.walk(cc.tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if cc.index == import_cell:
                    pass
                elif cc.index < import_cell and is_install_cell(cc):
                    # В ячейке установки допустима проверка наличия пакета.
                    pass
                elif isinstance(node, ast.Import) and all(
                        a.name == "google.colab" or
                        a.name.startswith("google.colab")
                        for a in node.names):
                    rep.add("WARN", cc.index, "imports_place",
                            "импорт google.colab вне ячейки импортов "
                            "(допустим внутри функции ручной загрузки)")
                elif isinstance(node, ast.ImportFrom) and (
                        node.module or "").startswith("google.colab"):
                    rep.add("WARN", cc.index, "imports_place",
                            "импорт google.colab вне ячейки импортов "
                            "(допустим внутри функции ручной загрузки)")
                else:
                    rep.add("FAIL", cc.index, "imports_place",
                            "импорт вне ячейки импортов: "
                            + ast.unparse(node))
                if isinstance(node, ast.Import) and len(node.names) > 1:
                    rep.add("WARN", cc.index, "imports_one_per_line",
                            "несколько модулей в одной строке: "
                            + ast.unparse(node))
            if isinstance(node, ast.Try):
                check_try_import(cc, node, rep)
            if isinstance(node, ast.Call) and isinstance(
                    node.func, ast.Name) and node.func.id == "__import__":
                rep.add("FAIL", cc.index, "dunder_import",
                        "__import__(...) вместо обычного импорта")
            if isinstance(node, ast.ImportFrom) and \
                    node.module == "__future__":
                if cc.index != import_cell:
                    rep.add("WARN", cc.index, "future_import",
                            "from __future__ действует только в своей ячейке")
    return import_cell


def check_try_import(cc: CodeCell, node: ast.Try, rep: Report) -> None:
    """try/except вокруг импорта: заглушки и тихие подмены — FAIL."""
    imports = [x for x in node.body
               if isinstance(x, (ast.Import, ast.ImportFrom))]
    if not imports:
        return
    names = [n for x in imports for n in imported_names(x)]
    modules = []
    for x in imports:
        if isinstance(x, ast.Import):
            modules += [a.name for a in x.names]
        else:
            modules.append(x.module or "")
    is_colab = all(m.startswith("google.colab") for m in modules)
    for handler in node.handlers:
        stub = False
        installs = False
        for sub in ast.walk(handler):
            if isinstance(sub, (ast.FunctionDef, ast.ClassDef)):
                stub = True
            if isinstance(sub, ast.Assign):
                targets = [t.id for t in sub.targets
                           if isinstance(t, ast.Name)]
                if set(targets) & set(names) and isinstance(
                        sub.value, ast.Constant) and sub.value.value is None:
                    stub = True
            if isinstance(sub, ast.Call) and "pip" in ast.unparse(sub):
                installs = True
        if stub:
            rep.add("FAIL", cc.index, "import_stub",
                    f"заглушка вместо импорта {modules}: при ошибке установки "
                    "ноутбук тихо подменит функции")
        elif installs:
            rep.add("WARN", cc.index, "import_try",
                    f"импорт {modules} в try с установкой в except")
        elif is_colab:
            pass
        else:
            rep.add("WARN", cc.index, "import_try",
                    f"импорт {modules} обёрнут в try/except")


PIN_RE = re.compile(
    r"['\"]?\b([A-Za-z0-9_.\-]+)\s*(==|<=|>=|<|>|~=)\s*[0-9][\w.\*]*",
)


def check_install(code: list[CodeCell], rep: Report) -> None:
    """Установка: только недостающие в Colab пакеты, без пинов и subprocess."""
    for cc in code:
        if not is_install_cell(cc):
            continue
        src = cc.source
        if re.search(r"\bpip\s+install\b[^\n]*\s-r\s", src) or (
                re.search(r"['\"]-r['\"]", src) and "pip" in src):
            rep.add("FAIL", cc.index, "install_requirements",
                    "pip install -r requirements.txt: ставит всё подряд, "
                    "включая предустановленное в Colab")
        for m in PIN_RE.finditer(src):
            pkg = m.group(1).lower()
            if pkg in COLAB_PREINSTALLED:
                rep.add("FAIL", cc.index, "install_pinned",
                        f"закреплена версия предустановленного пакета: "
                        f"{m.group(0).strip(chr(34) + chr(39))}")
        if "subprocess" in src and "pip" in src:
            rep.add("WARN", cc.index, "install_subprocess",
                    "pip запускается через subprocess; проще !pip install, "
                    "а флаги пропуска установки в сдаточном ноутбуке лишние")
        if re.search(r"SKIP_PIP|skip_pip", src):
            rep.add("WARN", cc.index, "install_skip_flag",
                    "служебный флаг пропуска установки")
        for m in re.finditer(r"['\"]([A-Za-z0-9_.\-]+)['\"]", src):
            pkg = m.group(1).lower()
            if pkg in COLAB_PREINSTALLED:
                rep.add("WARN", cc.index, "install_preinstalled",
                        f"ставится пакет {pkg}, который уже есть в Colab")


def literal_truth(node: ast.AST) -> bool | None:
    """Истина/ложь для литерала или None, если это не литерал."""
    if isinstance(node, ast.Constant):
        v = node.value
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.strip().lower() in TRUTHY
        if isinstance(v, (int, float)):
            return bool(v)
    return None


def check_dry_run(code: list[CodeCell], rep: Report) -> None:
    """Пробный режим не должен быть включён по умолчанию."""
    env_defaults: dict[str, bool] = {}
    for cc in code:
        if cc.tree is None:
            continue
        for node in ast.walk(cc.tree):
            # os.environ.get("...DRY_RUN...", "1") и os.getenv(...)
            if isinstance(node, ast.Call) and len(node.args) >= 2:
                fname = ast.unparse(node.func)
                if fname.endswith("environ.get") or fname.endswith("getenv"):
                    key = node.args[0]
                    if isinstance(key, ast.Constant) and isinstance(
                            key.value, str) and DRY_FLAG_RE.search(key.value):
                        val = literal_truth(node.args[1])
                        if val:
                            rep.add("FAIL", cc.index, "dry_run_default",
                                    f"{key.value} по умолчанию "
                                    f"{ast.unparse(node.args[1])}: без явной "
                                    "настройки идёт пробный прогон")
                        for parent in ast.walk(cc.tree):
                            if isinstance(parent, ast.Assign) and any(
                                    n is node for n in ast.walk(parent.value)):
                                for t in parent.targets:
                                    if isinstance(t, ast.Name) and \
                                            val is not None:
                                        env_defaults[t.id] = val
            # DRY_RUN = True
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and DRY_FLAG_RE.search(t.id):
                        if literal_truth(node.value) is True:
                            rep.add("FAIL", cc.index, "dry_run_default",
                                    f"{t.id} = {ast.unparse(node.value)}: "
                                    "пробный режим включён по умолчанию")
    # DRY_RUN = _dry not in (...) — проверяем через значение _dry
    for cc in code:
        if cc.tree is None:
            continue
        for node in ast.walk(cc.tree):
            if isinstance(node, ast.Assign) and isinstance(
                    node.value, ast.Compare):
                for t in node.targets:
                    if isinstance(t, ast.Name) and DRY_FLAG_RE.search(t.id):
                        left = node.value.left
                        if isinstance(left, ast.Name) and env_defaults.get(
                                left.id):
                            rep.add("WARN", cc.index, "dry_run_default",
                                    f"{t.id} вычисляется из {left.id}, "
                                    "который по умолчанию включает пробный "
                                    "режим (см. FAIL выше)")
    # Ветки пробного режима в коде
    branches = 0
    for cc in code:
        if cc.tree is None:
            continue
        for node in ast.walk(cc.tree):
            if isinstance(node, ast.If) and DRY_FLAG_RE.search(
                    ast.unparse(node.test)):
                branches += 1
    if branches:
        rep.add("WARN", None, "dry_run_branches",
                f"в коде {branches} ветвлений по пробному режиму; в сдаточном "
                "ноутбуке их лучше убрать")


def build_combined(code: list[CodeCell]) -> tuple[str, list[tuple[int, int]]]:
    """Склеивает код ячеек, вырезая noqa; возвращает карту строк."""
    text: list[str] = []
    mapping: list[tuple[int, int]] = []
    for cc in code:
        for offset, line in enumerate(strip_magics(cc.source).splitlines(), 1):
            # Убираем noqa вместе с остатком комментария.
            line = re.sub(r"#\s*flake8\s*:\s*noqa.*$", "", line,
                          flags=re.I)
            line = re.sub(r"#\s*noqa\b.*$", "", line, flags=re.I)
            text.append(line)
            mapping.append((cc.index, offset))
        text.append("")
        mapping.append((cc.index, 0))
    return "\n".join(text) + "\n", mapping


class Collector:
    """Сборщик сообщений pyflakes."""

    def __init__(self):
        self.messages = []
        self.errors = []

    def flake(self, message):
        self.messages.append(message)

    def unexpectedError(self, filename, msg):
        self.errors.append(str(msg))

    def syntaxError(self, filename, msg, lineno, offset, text):
        self.errors.append(f"синтаксис, строка {lineno}: {msg}")


def check_lint(code: list[CodeCell], rep: Report) -> None:
    """pyflakes по склейке кода без noqa; длинные строки считаем сами."""
    combined, mapping = build_combined(code)
    col = Collector()
    pyflakes_api.check(combined, "notebook", col)
    for err in col.errors:
        rep.add("FAIL", None, "lint", f"pyflakes: {err}")
    noqa_cells = sorted({cc.index for cc in code
                         if NOQA_FILE_RE.search(cc.source)
                         or NOQA_LINE_RE.search(cc.source)})
    if noqa_cells:
        rep.add("WARN", None, "noqa",
                f"в ячейках {noqa_cells} есть noqa; при проверке они вырезаны")
    for msg in col.messages:
        row = msg.lineno - 1
        cell = mapping[row][0] if 0 <= row < len(mapping) else None
        line = mapping[row][1] if 0 <= row < len(mapping) else 0
        text = msg.message % msg.message_args
        if isinstance(msg, pyflakes_messages.UndefinedName) or isinstance(
                msg, pyflakes_messages.UndefinedLocal):
            rep.add("FAIL", cell, "undefined_name",
                    f"строка {line}: {text}")
        elif isinstance(msg, pyflakes_messages.UndefinedExport):
            rep.add("FAIL", cell, "undefined_name", f"строка {line}: {text}")
        elif "__future__" in text and "beginning of the file" in text:
            continue
        else:
            rep.add("WARN", cell, "pyflakes", f"строка {line}: {text}")

    long_total = 0
    for cc in code:
        longs = [n for n, line in enumerate(cc.lines, 1)
                 if len(line.rstrip("\n")) > MAX_LINE]
        if longs:
            long_total += len(longs)
            rep.add("FAIL", cc.index, "line_length",
                    f"строк длиннее {MAX_LINE} символов: {len(longs)} "
                    f"(строки ячейки {longs[:6]}"
                    f"{'…' if len(longs) > 6 else ''})")
    if long_total:
        rep.add("FAIL", None, "line_length_total",
                f"всего строк длиннее {MAX_LINE} символов: {long_total}")


def own_returns(fn: ast.AST) -> list[ast.Return]:
    """Операторы return самой функции, без вложенных функций."""
    result = []

    def visit(node):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                                  ast.Lambda)):
                continue
            if isinstance(child, ast.Return):
                result.append(child)
            visit(child)

    visit(fn)
    return result


def last_stmt_is_pass(fn: ast.AST) -> bool:
    """Последний оператор тела функции — pass."""
    return bool(fn.body) and isinstance(fn.body[-1], ast.Pass)


def ends_with_pass(fn: ast.AST) -> bool:
    """Функция заканчивается на pass: он последний оператор тела или
    последний оператор последнего составного блока (цикла, if)."""
    node = fn
    while True:
        body = getattr(node, "body", None)
        if not body:
            return False
        last = body[-1]
        if isinstance(last, ast.Pass):
            return True
        if isinstance(last, (ast.For, ast.While, ast.If, ast.With,
                             ast.Try)):
            node = last
            continue
        return False


def count_pass(fn: ast.AST) -> int:
    """Число операторов pass внутри функции."""
    return sum(1 for n in ast.walk(fn) if isinstance(n, ast.Pass))


def iter_functions(tree: ast.Module):
    """Все функции и методы модуля."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node


def check_function_tails(code: list[CodeCell], rep: Report) -> None:
    """Функции, обрывающиеся на pass или без обещанного return (WARN)."""
    for cc in code:
        if cc.tree is None:
            continue
        for fn in iter_functions(cc.tree):
            returns = [r for r in own_returns(fn) if r.value is not None]
            doc = ast.get_docstring(fn) or ""
            ann = fn.returns
            ann_none = ann is None or (
                isinstance(ann, ast.Constant) and ann.value is None) or (
                isinstance(ann, ast.Name) and ann.id == "None")
            promises = bool(RETURNS_DOC_RE.search(doc)) or (
                ann is not None and not ann_none)
            if re.search(r"Возвращает\s*:?\s*\n?\s*(None|ничего)",
                         doc, re.I):
                promises = ann is not None and not ann_none
            if any(isinstance(x, (ast.Yield, ast.YieldFrom))
                   for x in ast.walk(fn)):
                promises = False
            if ends_with_pass(fn):
                rep.add("WARN", cc.index, "function_tail",
                        f"функция {fn.name} заканчивается на pass: возможно, "
                        "потерян конец функции")
            if promises and not returns:
                rep.add("WARN", cc.index, "function_return",
                        f"функция {fn.name} по docstring/аннотации возвращает "
                        "результат, но return со значением в ней нет")


def stmt_count(fn: ast.AST) -> int:
    """Число операторов в функции без docstring и вложенных функций."""
    body = fn.body[1:] if ast.get_docstring(fn) else fn.body
    return sum(1 for s in body for n in ast.walk(s)
               if isinstance(n, ast.stmt))


def src_functions(src_dir: Path) -> dict[str, list[tuple[str, ast.AST]]]:
    """Функции и методы из всех .py в каталоге src."""
    found: dict[str, list[tuple[str, ast.AST]]] = {}
    for path in sorted(src_dir.rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for fn in iter_functions(tree):
            found.setdefault(fn.name, []).append((path.name, fn))
    return found


def check_against_src(code: list[CodeCell], src_dir: Path,
                      rep: Report) -> None:
    """Сравнение одноимённых функций ноутбука и src по AST."""
    src = src_functions(src_dir)
    for cc in code:
        if cc.tree is None:
            continue
        for fn in iter_functions(cc.tree):
            if fn.name not in src or fn.name.startswith("__"):
                continue
            nb_ret = any(r.value is not None for r in own_returns(fn))
            cands = src[fn.name]
            # Лучший кандидат — с тем же числом операторов или ближайший.
            best = min(cands, key=lambda c: abs(
                stmt_count(c[1]) - stmt_count(fn)))
            fname, sfn = best
            src_ret = any(r.value is not None for r in own_returns(sfn))
            nb_n, src_n = stmt_count(fn), stmt_count(sfn)
            problems = []
            if src_ret and not nb_ret:
                problems.append(
                    "в src есть return со значением, в ноутбуке нет")
            src_pass = min(count_pass(c[1]) for c in cands)
            if ends_with_pass(fn) and count_pass(fn) > src_pass:
                problems.append("в ноутбуке функция заканчивается на pass, "
                                "которого нет в src")
            if problems and ends_with_pass(fn):
                rep.add("FAIL", cc.index, "src_compare",
                        f"{fn.name} ({fname}): " + "; ".join(problems)
                        + f"; операторов: ноутбук {nb_n}, src {src_n}")
            elif problems:
                rep.add("WARN", cc.index, "src_compare",
                        f"{fn.name} ({fname}): " + "; ".join(problems)
                        + f"; операторов: ноутбук {nb_n}, src {src_n}"
                        "; возможно, функция переписана (например, рисует "
                        "вместо возврата) — сверить глазами")
            elif nb_n != src_n:
                rep.add("WARN", cc.index, "src_compare",
                        f"{fn.name} ({fname}): число операторов отличается: "
                        f"ноутбук {nb_n}, src {src_n}; "
                        "сверить перенос глазами")


class DupKeyFinder(ast.NodeVisitor):
    """Ищет повторяющиеся ключи в литералах словарей."""

    def __init__(self):
        self.dups: list[str] = []

    def visit_Dict(self, node: ast.Dict):
        seen = set()
        for key in node.keys:
            if isinstance(key, ast.Constant):
                k = key.value
                if k in seen:
                    self.dups.append(repr(k))
                seen.add(k)
        self.generic_visit(node)


def check_json_and_keys(code: list[CodeCell], rep: Report) -> None:
    """json.loads от строкового литерала, дубли ключей словарей."""
    for cc in code:
        if cc.tree is None:
            continue
        finder = DupKeyFinder()
        finder.visit(cc.tree)
        for d in finder.dups:
            rep.add("FAIL", cc.index, "dup_dict_key",
                    f"ключ {d} повторяется в литерале словаря")
        for node in ast.walk(cc.tree):
            if not (isinstance(node, ast.Call) and isinstance(
                    node.func, ast.Attribute) and node.func.attr == "loads"):
                continue
            if not node.args or not isinstance(node.args[0], ast.Constant):
                continue
            text = node.args[0].value
            if not isinstance(text, str) or text.strip()[:1] not in "{[":
                continue
            rep.add("FAIL", cc.index, "json_literal",
                    "конфиг/манифест задан строкой JSON через json.loads; "
                    "нужен обычный словарь Python")
            dups_exact: list = []
            lower: dict[str, int] = {}

            def hook(pairs):
                keys = [k for k, _ in pairs]
                dups_exact.extend(k for k in set(keys) if keys.count(k) > 1)
                return dict(pairs)

            try:
                obj = json.loads(text, object_pairs_hook=hook)
            except ValueError:
                continue
            for d in dups_exact:
                rep.add("FAIL", cc.index, "dup_dict_key",
                        f"ключ {d!r} повторяется в JSON-строке")
            if isinstance(obj, dict):
                for k in obj:
                    lower[k.lower()] = lower.get(k.lower(), 0) + 1
                same = sorted(k for k, v in lower.items() if v > 1)
                if same:
                    rep.add("WARN", cc.index, "dup_config_key",
                            "ключи конфига дублируются в разном регистре: "
                            + ", ".join(same))


def target_names(target: ast.AST) -> list[str]:
    """Имена, которым присваивает цель."""
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        return [n for e in target.elts for n in target_names(e)]
    return []


def check_dead_code(code: list[CodeCell], rep: Report) -> None:
    """Переменные и функции верхнего уровня, которые нигде не используются."""
    defined: dict[str, tuple[int, str]] = {}
    used: set[str] = set()
    assigned_mirror: list[tuple[int, str, str]] = []
    for cc in code:
        if cc.tree is None:
            continue
        for node in cc.tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef)):
                defined.setdefault(node.name, (cc.index, "функция"))
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    for name in target_names(t):
                        defined.setdefault(name, (cc.index, "переменная"))
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                for name in target_names(node.target):
                    defined.setdefault(name, (cc.index, "переменная"))
        for node in ast.walk(cc.tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                used.add(node.id)
            elif isinstance(node, ast.Attribute):
                pass
        # Имена, упомянутые в строках (например, через globals()), считаем
        # использованными, чтобы не было ложных срабатываний.
        for s in re.findall(r"['\"]([A-Za-z_]\w*)['\"]", cc.source):
            used.add(s)
    dead = [(n, c, k) for n, (c, k) in defined.items()
            if n not in used and not n.startswith("_")]
    for name, cell, kind in sorted(dead, key=lambda x: x[1]):
        rep.add("WARN", cell, "dead_code",
                f"{kind} {name} определена, но нигде не используется")
    return assigned_mirror


def check_mirrors(code: list[CodeCell], rep: Report) -> None:
    """Зеркало, совпадающее с основным адресом: X_MIRROR = X."""
    consts: dict[str, str] = {}
    for cc in code:
        if cc.tree is None:
            continue
        for node in cc.tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and \
                    isinstance(node.targets[0], ast.Name):
                if isinstance(node.value, ast.Constant) and isinstance(
                        node.value.value, str):
                    consts[node.targets[0].id] = node.value.value
    for cc in code:
        if cc.tree is None:
            continue
        for node in cc.tree.body:
            if not (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)):
                continue
            name = node.targets[0].id
            if not re.search(r"MIRROR|BACKUP|FALLBACK|RESERVE", name, re.I):
                continue
            val = node.value
            if isinstance(val, ast.Name):
                same_name = re.sub(r"_?(MIRROR|BACKUP|FALLBACK|RESERVE)_?",
                                   "_", name, flags=re.I).strip("_")
                base = val.id
                if base == same_name or base in name or (
                        consts.get(base) is not None
                        and consts.get(base) == consts.get(name)):
                    rep.add("FAIL", cc.index, "mirror_self",
                            f"{name} = {base}: зеркало совпадает с основным "
                            "источником")
            elif isinstance(val, ast.Constant) and isinstance(val.value, str):
                base = re.sub(r"_?(MIRROR|BACKUP|FALLBACK|RESERVE)_?(URL)?",
                              "", name, flags=re.I)
                for other, oval in consts.items():
                    if other != name and oval == val.value and (
                            other.startswith(base[:6]) or base[:6] in other):
                        rep.add("FAIL", cc.index, "mirror_self",
                                f"{name} совпадает с {other}: зеркала нет")
                        break


def check_cell_sizes(code: list[CodeCell], rep: Report, limit: int) -> None:
    """Длинные ячейки и слишком большое число кодовых ячеек."""
    for cc in code:
        n = len(cc.lines)
        if n > 150:
            rep.add("FAIL", cc.index, "cell_size",
                    f"{n} строк, максимум 150")
        elif n > limit:
            rep.add("WARN", cc.index, "cell_size",
                    f"{n} строк, ориентир до {limit}")
    if len(code) > MAX_CODE_CELLS:
        rep.add("FAIL", None, "cell_count",
                f"кодовых ячеек {len(code)}, максимум {MAX_CODE_CELLS}")
    # Ячейки из пары строк, которые только вызывают функции.
    for cc in code:
        if cc.tree is None:
            continue
        body = [s for s in cc.tree.body]
        meaningful = [line for line in cc.lines[1:]
                      if line.strip() and not line.strip().startswith("#")]
        if body and len(meaningful) <= 3 and all(
                isinstance(s, (ast.Expr, ast.Assign)) for s in body):
            rep.add("WARN", cc.index, "tiny_cell",
                    f"короткая ячейка ({len(meaningful)} строки кода): "
                    "проверьте, что это не вызов функции из чужого раздела")


def is_heading(text: str) -> bool:
    """Markdown-заголовок раздела."""
    return bool(re.match(r"^\s*#{1,4}\s", text))


def check_markdown(nb: dict, code: list[CodeCell], rep: Report) -> None:
    """md перед крупными блоками и md-выводы после логических блоков."""
    cells = nb["cells"]
    code_idx = {cc.index for cc in code}
    # md перед блоком: перед первой кодовой ячейкой после md-заголовка или
    # в начале каждой серии кодовых ячеек должен стоять md.
    for cc in code:
        prev = cells[cc.index - 1] if cc.index > 0 else None
        if prev is None or prev.get("cell_type") != "markdown":
            if cc.index > 0 and (cc.index - 1) in code_idx:
                continue  # продолжение блока
            rep.add("WARN", cc.index, "md_before_block",
                    "перед началом блока нет md-описания")
    # md-выводы после блока: серия кодовых ячеек, среди которых есть вывод,
    # должна заканчиваться md-ячейкой.
    i = 0
    n = len(cells)
    while i < n:
        if cells[i].get("cell_type") != "code":
            i += 1
            continue
        j = i
        has_out = False
        while j < n and cells[j].get("cell_type") == "code":
            has_out = has_out or bool(cells[j].get("outputs"))
            j += 1
        if has_out:
            nxt = cells[j] if j < n else None
            if nxt is None or nxt.get("cell_type") != "markdown":
                rep.add("WARN", j - 1, "md_after_block",
                        "после блока с выводом нет md-ячейки с выводами")
        i = j


NUM_RE = re.compile(r"\d+[.,]\d+|\b\d{2,}\b")


def check_outputs(nb: dict, code: list[CodeCell], rep: Report) -> None:
    """Есть ли сохранённые выводы прогона и откуда числа в md-выводах."""
    cells = nb["cells"]
    with_out = [cc.index for cc in code if cc.outputs]
    if not with_out:
        rep.add("WARN", None, "no_outputs",
                "в ноутбуке нет сохранённых выводов: полного прогона не видно")
    concl_with_numbers = []
    for i, c in enumerate(cells):
        if c.get("cell_type") != "markdown":
            continue
        text = cell_source(c)
        head = text.strip().splitlines()[0] if text.strip() else ""
        if re.search(r"(?i)(вывод|итог)", head) and len(
                NUM_RE.findall(text)) >= 2:
            concl_with_numbers.append(i)
    if concl_with_numbers and not with_out:
        rep.add("WARN", None, "conclusions_without_outputs",
                f"md-выводы с числами (ячейки {concl_with_numbers}), но у "
                "кодовых ячеек нет сохранённых выводов: возможно, выводы "
                "написаны не по этому прогону")
    errors = [cc.index for cc in code for o in cc.outputs
              if isinstance(o, dict) and o.get("output_type") == "error"]
    if errors:
        rep.add("FAIL", None, "run_errors",
                "в сохранённых выводах есть ошибки, ячейки "
                f"{sorted(set(errors))}")


def check_versions(code: list[CodeCell], rep: Report) -> None:
    """Печать версий пакетов (требование воспроизводимости)."""
    printed = False
    for cc in code:
        if cc.tree is None:
            continue
        for node in ast.walk(cc.tree):
            if isinstance(node, ast.Call) and isinstance(
                    node.func, ast.Name) and node.func.id in ("print",
                                                              "display"):
                if VERSION_RE.search(ast.unparse(node)):
                    printed = True
    if not printed:
        rep.add("WARN", None, "versions",
                "не найдена печать версий пакетов (python, torch, numpy, …)")


def header_features(nb: dict) -> dict[str, bool]:
    """Признаки шапки: заголовок, ФИО, группа, вариант, таблица, прогон."""
    first_md = next((c for c in nb["cells"]
                     if c.get("cell_type") == "markdown"), None)
    text = cell_source(first_md) if first_md else ""
    return {
        "заголовок #": bool(re.match(r"^\s*#\s", text)),
        "ФИО исполнителя": bool(re.search(
            r"(Выполнил[аи]?|Автор)\s*:", text)),
        "группа": bool(re.search(r"\b[МM]\d{2}-\d{3}\b", text)),
        "вариант": bool(re.search(r"(?i)вариант", text)),
        "таблица параметров": bool(re.search(
            r"\|\s*Параметр\s*\|", text)),
        "строка о прогоне": bool(re.search(r"(?i)прогон", text)),
    }


def check_reference(nb: dict, ref: dict, code: list[CodeCell],
                    rep: Report) -> None:
    """Сверка шапки и первых ячеек с эталонным ноутбуком."""
    want = header_features(ref)
    got = header_features(nb)
    for key, needed in want.items():
        if needed and not got[key]:
            rep.add("FAIL", 0, "header",
                    f"в шапке нет элемента эталона: {key}")
    ref_code = [c for c in ref["cells"] if c.get("cell_type") == "code"]
    ref_titles = [re.sub(r"^\s*#\s*@title\s*", "",
                         cell_source(c).splitlines()[0]).strip().lower()
                  for c in ref_code[:2] if cell_source(c).splitlines()]
    got_titles = [re.sub(r"^\s*#\s*@title\s*", "",
                         cc.lines[0]).strip().lower()
                  for cc in code[:2] if cc.lines]
    if ref_titles and got_titles:
        ref_install = any("установ" in t for t in ref_titles)
        got_install = bool(code) and is_install_cell(code[0])
        if ref_install != got_install:
            rep.add("WARN", code[0].index if code else None, "first_cells",
                    "порядок первых ячеек отличается от эталона "
                    f"(эталон: {ref_titles}; ноутбук: {got_titles})")


def check_repo_refs(nb: dict, rep: Report) -> None:
    """Ссылки на репозиторий в автономном ноутбуке."""
    for i, c in enumerate(nb["cells"]):
        text = cell_source(c)
        if c.get("cell_type") == "code":
            text = "\n".join(text.splitlines())
        for pat, label in ((r"\bgit\s+clone\b", "git clone"),
                           (r"\bimport\s+src\b|\bfrom\s+src[\s.]",
                            "import src"),
                           (r"requirements\.txt", "requirements.txt")):
            if re.search(pat, text):
                rep.add("WARN", i, "repo_dependency",
                        f"упоминание {label}: для автономного ноутбука "
                        "это запрещено")


# ---------------------------------------------------------------- запуск

def run_checks(nb: dict, ref: dict | None, src: Path | None,
               max_cell_lines: int) -> Report:
    """Выполняет все проверки и возвращает отчёт."""
    rep = Report()
    code = [parse_cell(i, c) for i, c in enumerate(nb["cells"])
            if c.get("cell_type") == "code"]
    check_titles(code, rep)
    check_imports(code, rep)
    check_install(code, rep)
    check_dry_run(code, rep)
    check_lint(code, rep)
    check_function_tails(code, rep)
    if src is not None:
        check_against_src(code, src, rep)
    check_json_and_keys(code, rep)
    check_dead_code(code, rep)
    check_mirrors(code, rep)
    check_cell_sizes(code, rep, max_cell_lines)
    check_markdown(nb, code, rep)
    check_outputs(nb, code, rep)
    check_versions(code, rep)
    check_repo_refs(nb, rep)
    if ref is not None:
        check_reference(nb, ref, code, rep)
    return rep


def print_report(path: Path, nb: dict, rep: Report) -> None:
    """Печатает отчёт по-русски."""
    n_code = sum(1 for c in nb["cells"] if c.get("cell_type") == "code")
    print(f"Ноутбук: {path}")
    print(f"Ячеек: {len(nb['cells'])}, из них кодовых: {n_code}")
    order = {"FAIL": 0, "WARN": 1}
    items = sorted(rep.items, key=lambda f: (
        order[f.level], -1 if f.cell is None else f.cell, f.rule))
    for level in ("FAIL", "WARN"):
        group = [f for f in items if f.level == level]
        print(f"\n=== {level}: {len(group)} ===")
        for f in group:
            where = "весь ноутбук" if f.cell is None else f"ячейка {f.cell}"
            print(f"[{level}] {where} | {f.rule} | {f.message}")
    verdict = "FAIL" if rep.count("FAIL") else "OK"
    print(f"\nИтог: {verdict} (FAIL: {rep.count('FAIL')}, "
          f"WARN: {rep.count('WARN')})")
    if verdict == "OK":
        print("Статическая проверка пройдена. Это не приёмка: нужны чтение "
              "кода глазами и полный прогон с чистого ядра.")


def main(argv: list[str] | None = None) -> int:
    """Точка входа: разбор аргументов, проверки, отчёт, код возврата."""
    parser = argparse.ArgumentParser(
        description="Статическая приёмочная проверка ipynb-ноутбука.")
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--reference", type=Path, default=None,
                        help="эталонный ноутбук для сверки шапки")
    parser.add_argument("--src", type=Path, default=None,
                        help="каталог src/ для сверки переноса функций")
    parser.add_argument("--json", type=Path, default=None,
                        help="сохранить отчёт в JSON")
    parser.add_argument("--max-cell-lines", type=int,
                        default=DEFAULT_MAX_CELL_LINES)
    args = parser.parse_args(argv)

    if pyflakes_api is None:
        print("ОШИБКА: pyflakes не установлен, проверка неопределённых имён "
              "невозможна. Установите pyflakes (pip install pyflakes) и "
              "повторите. Проверка НЕ пройдена.", file=sys.stderr)
        return 2
    try:
        nb = load_notebook(args.notebook)
        ref = load_notebook(args.reference) if args.reference else None
    except (OSError, ValueError) as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 2
    if args.src is not None and not args.src.is_dir():
        print(f"ОШИБКА: каталог src не найден: {args.src}", file=sys.stderr)
        return 2

    rep = run_checks(nb, ref, args.src, args.max_cell_lines)
    print_report(args.notebook, nb, rep)
    if args.json:
        args.json.write_text(json.dumps(
            [f.__dict__ for f in rep.items], ensure_ascii=False, indent=1),
            encoding="utf-8")
    return 1 if rep.count("FAIL") else 0


if __name__ == "__main__":
    sys.exit(main())
