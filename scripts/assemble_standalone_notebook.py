#!/usr/bin/env python3
"""Сборка notebooks/avo_moment_anomaly_UCR_standalone.ipynb из manifest + code."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "notebooks" / "standalone_manifest.json"
CODE_DIR = ROOT / "notebooks" / "standalone_code"
OUT_NB = ROOT / "notebooks" / "avo_moment_anomaly_UCR_standalone.ipynb"


def _cell_md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}


def _cell_code(text: str) -> dict:
    if not text.lstrip().startswith("# @title"):
        raise ValueError("code cell without # @title")
    return {
        "cell_type": "code",
        "metadata": {},
        "outputs": [],
        "source": [text if text.endswith("\n") else text + "\n"],
        "execution_count": None,
    }


def main() -> int:
    spec = json.loads(MANIFEST.read_text(encoding="utf-8"))
    texts = spec["markdown_texts"]
    cells = []
    for entry in spec["cells"]:
        if "markdown" in entry:
            key = entry["markdown"]
            cells.append(_cell_md(texts[key]))
        elif "code" in entry:
            path = CODE_DIR / entry["code"]
            src = path.read_text(encoding="utf-8")
            cells.append(_cell_code(src))
        else:
            raise ValueError(entry)
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11.0"},
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
        },
        "cells": cells,
    }
    OUT_NB.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    n_code = sum(1 for c in cells if c["cell_type"] == "code")
    print(f"Wrote {OUT_NB} cells={len(cells)} code={n_code}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())