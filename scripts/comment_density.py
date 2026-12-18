"""Независимая метрика плотности комментариев (Архи)."""
# Считаем строки кода без docstring; # не входят в code, но в com.
# Порог файла: len(comments) >= len(code)//10; иначе BAD.
# Тело функции: при >=6 строк кода — минимум один # на ~10 строк.
import ast, glob, io, re, sys, tokenize
from pathlib import Path
from collections import Counter

_TEMPLATE = re.compile(
    r"Участок|логический блок \(\d+\)|Начало кода функции|Проверка/шаг функции"
)


def _counting_comments(src: str) -> set[int]:
    """Номера строк с #, засчитываемыми в метрику (без шаблонов и массовых дублей)."""
    texts: dict[int, str] = {}
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT:
            texts[tok.start[0]] = tok.string.lstrip("#").strip()
    dup_keys = {t for t, n in Counter(texts.values()).items() if n >= 3}
    # Шаблоны и копипаст ≥3 не раздувают метрику при чистке комментариев.
    valid: set[int] = set()
    for ln, text in texts.items():
        if _TEMPLATE.search(text):
            continue
        if text in dup_keys:
            continue
        valid.add(ln)
    return valid


def code_lines(src):
    """Возвращает AST и множества номеров строк с кодом и комментариями."""
    # Разбор AST + tokenize: множества номеров строк кода и комментариев.
    t = ast.parse(src); doc = set()
    for n in ast.walk(t):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body \
           and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], 'value', None), ast.Constant) \
           and isinstance(n.body[0].value.value, str):
            doc.update(range(n.body[0].lineno, n.body[0].end_lineno + 1))
    valid_com = _counting_comments(src)
    com = set(); code = set()
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT:
            if tok.start[0] in valid_com:
                com.add(tok.start[0])
        elif tok.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER):
            for l in range(tok.start[0], tok.end[0] + 1):
                if l not in doc: code.add(l)
    return t, com, code

def main() -> int:
    """Проверяет плотность комментариев в src/ и scripts/."""
    bad = 0
    root = Path(__file__).resolve().parents[1]
    files = sorted(
        glob.glob(str(root / "src" / "*.py"))
        + glob.glob(str(root / "scripts" / "*.py"))
    )
    for f in files:
        src = open(f, encoding="utf-8").read()
        t, com, code = code_lines(src)
        n = len(code)
        c = len(com)
        need = n // 10
        fn_bad = []
        for fn in ast.walk(t):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                rng = set(range(fn.lineno + 1, fn.end_lineno + 1))
                body_code = len(rng & code)
                body_com = len(rng & com)
                if body_code >= 6 and body_com < max(1, body_code // 10):
                    fn_bad.append(f"{fn.name}({body_code}/{body_com})")
        ok = c >= need and not fn_bad
        bad += not ok
        tag = "OK " if ok else "BAD"
        fb = fn_bad[:6]
        tail = "..." if len(fn_bad) > 6 else ""
        print(
            f"{tag} {f}: code={n} comments={c} need>={need} fn_bad={fb}{tail}"
        )
    print("BAD files:", bad)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())