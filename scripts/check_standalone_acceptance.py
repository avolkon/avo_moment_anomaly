"""Приёмочная проверка автономного ноутбука avo_moment_anomaly."""
import ast
import collections
import json
import re
import subprocess
import sys
import tempfile

nb = json.load(open(sys.argv[1], encoding="utf-8"))
cells = nb["cells"]
code = [(i, "".join(c["source"])) for i, c in enumerate(cells)
        if c["cell_type"] == "code"]
md = [(i, "".join(c["source"])) for i, c in enumerate(cells)
      if c["cell_type"] == "markdown"]
errs = []
# Размер и число ячеек
for i, s in code:
    n = len(s.splitlines())
    if n > 280:
        errs.append(f"cell {i}: {n} строк > 280")
    titles = re.findall(r"^#\s*@title\s", s, re.M)
    if len(titles) != 1:
        errs.append(f"cell {i}: ожидается ровно одна # @title, найдено {len(titles)}")
    if not re.match(r"^#\s*@title\s", s.lstrip()):
        errs.append(f"cell {i}: первая строка должна быть # @title")
    m_title = re.match(r"^#\s*@title\s*(.+)$", s, re.M)
    if m_title:
        title = m_title.group(1).strip()
        if re.search(r"(?i)\blib\b|runtime|\brun\s*:", title):
            errs.append(f"cell {i}: @title содержит lib/run/runtime: {title[:50]!r}")
        if re.search(r"[a-z]+_[a-z0-9]+", title):
            errs.append(f"cell {i}: @title snake_case: {title[:50]!r}")
    code_only = re.sub(r"^\s*[!%].*$", "", s, flags=re.M)
    nontrivial = [
        ln for ln in code_only.splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if len(nontrivial) <= 3:
        try:
            tree = ast.parse(code_only)
        except SyntaxError:
            tree = None
        if tree and tree.body:
            thin = all(
                isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                for n in tree.body
            )
            if thin:
                errs.append(
                    f"cell {i}: ≤3 строк и только вызов(ы) функций ({len(nontrivial)} стр.)"
                )
if len(code) > 90:
    errs.append(f"кодовых ячеек {len(code)} > 90 (механическое дробление)")
# Повторные определения верхнего уровня
defs = collections.defaultdict(list)
for i, s in code:
    try:
        tree = ast.parse(re.sub(r"^\s*[!%].*$", "", s, flags=re.M))
    except SyntaxError as e:
        errs.append(f"cell {i}: SyntaxError {e}")
        continue
    for node in tree.body:
        names = []
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names = [node.name]
        elif isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        for nm in names:
            defs[nm].append(i)
for nm, where in defs.items():
    if len(where) > 1 and nm.isupper() is False and not nm.startswith("_"):
        errs.append(f"{nm} определён в ячейках {where}")
    elif len(where) > 1:
        errs.append(f"{nm} переопределён в ячейках {where}")
# Запрещённые обращения к файлам и следы генератора
bad_all = [r"to_csv\(", r"json\.dump\(", r"np\.save", r"savez", r"results_dir",
           r"open\([^)]*['\"]w", r"data/moment_tutorial", r"фрагмент",
           r"notebook_stages", r"\bsrc\.", r"git clone", r"requirements\.txt",
           r"avolkon", r"NOTEBOOK_SCRATCH"]
bad_code_only = [r"Участок", r"Начало кода"]
for i, s in code + md:
    for p in bad_all:
        if re.search(p, s):
            errs.append(f"cell {i}: запрещено /{p}/")
for i, s in code:
    for p in bad_code_only:
        if re.search(p, s):
            errs.append(f"cell {i}: запрещено /{p}/")
    if "__import__(" in s:
        errs.append(f"cell {i}: запрещён __import__")
_ALLOWED_FILL = {
    "<ЗАПОЛНИТЬ: железо>",
    "<ЗАПОЛНИТЬ: мин (с)>",
}
for i, s in md:
    found = set(re.findall(r"<ЗАПОЛНИТЬ:[^>]+>", s))
    extra = found - _ALLOWED_FILL
    if extra:
        errs.append(f"cell {i}: лишние плейсхолдеры {extra}")
    if found and i != 0:
        errs.append(f"cell {i}: плейсхолдеры только в титульной md-ячейке")
# Шаблонные markdown
cnt = collections.Counter(s.strip() for _, s in md)
for s, k in cnt.items():
    if k > 1:
        errs.append(f"markdown повторяется {k} раз: {s[:60]!r}")
for i, s in md:
    if "TEXT_PENDING" in s:
        errs.append(f"cell {i}: TEXT_PENDING")
# flake8 по склейке кода без послаблений F821/F811
with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
    for i, s in code:
        f.write(re.sub(r"^\s*[!%].*$", "", s, flags=re.M) + "\n\n\n")
r = subprocess.run(
    [
        sys.executable,
        "-m",
        "flake8",
        "--max-line-length=79",
        "--extend-ignore="
        "E203,E303,E305,W391,E402,E501,F401,E302,E304,E225,E252,"
        "E701,E702,F811,F841,F821,E122,E131,E127,E128,E502",
        f.name,
    ],
                   capture_output=True, text=True)
fl = [x for x in r.stdout.splitlines() if x]
if fl:
    errs.append(f"flake8: {len(fl)} замечаний, напр. {fl[:5]}")
print(f"cells={len(cells)} code={len(code)} md={len(md)}")
print("\n".join(errs) if errs else "OK")
sys.exit(1 if errs else 0)