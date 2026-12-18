#!/usr/bin/env python3
"""Полный прогон эксперимента (GPU в Colab; CPU --dry-run)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import RESULTS_DIR
from src.pipeline_full import load_run_config, run_full_pipeline

pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)


def print_tables(dfs: dict) -> None:
    # Участок: логический блок (1).
    """Печатает все итоговые таблицы без обрезки."""
    # Начало кода функции print_tables.
    for name, df in dfs.items():
        print("\n" + "=" * 72)
        print(name)
        print("=" * 72)
        print(df.to_string(index=False))


def main() -> int:
    # Участок: основная логика скрипта (1).
    """CLI: загрузка конфига и запуск run_full_pipeline с печатью таблиц."""
    # Начало кода функции main.
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default=str(RESULTS_DIR / "run_config.json")
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    # Загрузка JSON-конфига и полный прогон с артефактами в results/.
    cfg = load_run_config(Path(args.config))
    dfs = run_full_pipeline(cfg, dry_run=args.dry_run)
    print_tables(dfs)
    timing_path = RESULTS_DIR / "full_run_timing.csv"
    # Дополнительная печать тайминга стадий, если CSV уже записан.
    if timing_path.exists():
        print("\n" + "=" * 72)
        print("full_run_timing")
        print("=" * 72)
        print(pd.read_csv(timing_path).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
