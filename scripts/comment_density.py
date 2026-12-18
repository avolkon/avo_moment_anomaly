"""Независимая метрика плотности комментариев (Архи)."""
# Считаем строки кода без docstring; # не входят в code, но в com.
# Порог файла: len(comments) >= len(code)//10; иначе BAD.
# Тело функции: при >=6 строк кода — минимум один # на ~10 строк.
import ast, glob, io, sys, tokenize

def code_lines(src):
    """Возвращает AST и множества номеров строк с кодом и комментариями."""
    # Разбор AST + tokenize: множества номеров строк кода и комментариев.
    t = ast.parse(src); doc = set()
    for n in ast.walk(t):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body \
           and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], 'value', None), ast.Constant) \
           and isinstance(n.body[0].value.value, str):
            doc.update(range(n.body[0].lineno, n.body[0].end_lineno + 1))
    com = set(); code = set()
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT: com.add(tok.start[0])
        elif tok.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER):
            for l in range(tok.start[0], tok.end[0] + 1):
                if l not in doc: code.add(l)
    return t, com, code

bad = 0
files = sorted(glob.glob('src/*.py') + glob.glob('scripts/*.py'))
for f in files:
    src = open(f, encoding='utf-8').read(); t, com, code = code_lines(src)
    n = len(code); c = len(com); need = n // 10
    fn_bad = []
    for fn in ast.walk(t):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            rng = set(range(fn.lineno + 1, fn.end_lineno + 1))
            body_code = len(rng & code); body_com = len(rng & com)
            if body_code >= 6 and body_com < max(1, body_code // 10):
                fn_bad.append(f"{fn.name}({body_code}/{body_com})")
    ok = c >= need and not fn_bad
    bad += (not ok)
    print(f"{'OK ' if ok else 'BAD'} {f}: code={n} comments={c} need>={need} fn_bad={fn_bad[:6]}{'...' if len(fn_bad)>6 else ''}")
print('BAD files:', bad); sys.exit(1 if bad else 0)