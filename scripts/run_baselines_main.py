#!/usr/bin/env python3
"""Оценка бейзлайнов B0–B2 на основном ряде 198."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from src.pipeline_main import run_baselines_main


def main() -> int:
    """Запускает бейзлайны и печатает таблицу."""
    # Проверка/шаг функции main.
    df = run_baselines_main()
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
