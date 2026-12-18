#!/usr/bin/env python3
"""Считает строки файла и строки с # комментариями."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    """Печатает таблицу lines/comments для каждого .py в src/."""
    src = ROOT / "src"
    rows = []
    for path in sorted(src.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        n_lines = len(text.splitlines())
        n_comments = sum(
            1 for ln in text.splitlines() if ln.lstrip().startswith("#")
        )
        rows.append((path.name, n_lines, n_comments))
    for name, nl, nc in rows:
        print(f"{nl}\t{nc}\t{name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
