#!/usr/bin/env python3
"""Запуск контрольных точек A и B (CPU/GPU)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from src.protocol_checkpoint import run_protocol_checkpoints  # noqa: E402


def main() -> int:
    """CLI для таблицы контрольных точек протокола (варианты A/B)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-size", default="large")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    # Таблица A/B для ручной сверки с butorial replica в CI/Colab.
    df = run_protocol_checkpoints(args.model_size, args.device)
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
