#!/usr/bin/env python3
"""Split standalone_code/*.py files longer than max_lines for Colab cells."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "notebooks" / "standalone_code"
MANIFEST = ROOT / "notebooks" / "standalone_manifest.json"
MAX_LINES = 145


def _top_level_ranges(src: str) -> list[tuple[int, int]]:
    lines = src.splitlines(keepends=True)
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return [(0, len(lines))]
    starts = sorted({0, *(n.lineno - 1 for n in tree.body), len(lines)})
    chunks = []
    for a, b in zip(starts, starts[1:]):
        if b > a:
            chunks.append((a, b))
    return chunks or [(0, len(lines))]


def split_source(src: str, max_lines: int) -> list[str]:
    lines = src.splitlines(keepends=True)
    if len(lines) <= max_lines:
        return [src]
    title_m = re.match(r"^(#\s*@title[^\n]*\n)", src)
    title = title_m.group(1) if title_m else ""
    body = src[len(title) :] if title else src
    parts: list[str] = []
    buf: list[str] = []
    buf_n = len(title.splitlines()) if title else 0

    def flush():
        nonlocal buf, buf_n
        if not buf:
            return
        text = title + "".join(buf) if title and not parts else "".join(buf)
        if parts and not text.lstrip().startswith("# @title"):
            base = title.strip().removeprefix("# @title").strip()
            text = f"# @title {base} (продолжение)\n" + "".join(buf)
        parts.append(text if text.endswith("\n") else text + "\n")
        buf = []
        buf_n = 0

    body_lines = body.splitlines(keepends=True)

    def _trim_trailing_decorator() -> None:
        nonlocal buf, buf_n
        while buf and buf[-1].strip().startswith("@"):
            body_lines.insert(0, buf.pop())
            buf_n = max(0, buf_n - 1)

    for start, end in _top_level_ranges(body):
        block = body_lines[start:end]
        if buf_n + len(block) > max_lines and buf:
            _trim_trailing_decorator()
            flush()
        if len(block) > max_lines:
            flush()
            step = max_lines - 2
            sub = "".join(block)
            sublines = sub.splitlines(keepends=True)
            for i in range(0, len(sublines), step):
                chunk = sublines[i : i + step]
                pref = title if not parts else (
                    f"# @title {title.strip()[8:].strip()} (продолжение)\n"
                    if title
                    else "# @title (продолжение)\n"
                )
                parts.append(pref + "".join(chunk))
            continue
        buf.extend(block)
        buf_n += len(block)
    _trim_trailing_decorator()
    flush()
    return parts


def main() -> int:
    spec = json.loads(MANIFEST.read_text(encoding="utf-8"))
    new_cells = []
    changed = False
    for entry in spec["cells"]:
        if "code" not in entry:
            new_cells.append(entry)
            continue
        fn = entry["code"]
        path = CODE / fn
        src = path.read_text(encoding="utf-8")
        if len(src.splitlines()) <= MAX_LINES:
            new_cells.append(entry)
            continue
        chunks = split_source(src, MAX_LINES)
        if len(chunks) == 1:
            new_cells.append(entry)
            continue
        stem = path.stem
        ext = path.suffix
        names = []
        for i, chunk in enumerate(chunks):
            if i == 0:
                names.append(fn)
                path.write_text(chunk, encoding="utf-8")
            else:
                part = f"{stem}__part{i+1}{ext}"
                (CODE / part).write_text(chunk, encoding="utf-8")
                names.append(part)
        new_cells.extend({"code": n} for n in names)
        changed = True
        print("split", fn, "->", names)
    if changed:
        spec["cells"] = new_cells
        MANIFEST.write_text(
            json.dumps(spec, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())