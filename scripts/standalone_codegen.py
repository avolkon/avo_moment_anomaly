"""Утилиты сборки автономного ноутбука: склейка src без import src."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_SRC_IMPORT = re.compile(r"^\s*(from src\.|import src\b)")


def strip_src_imports(text: str) -> str:
    """Удаляет импорты пакета src — код живёт в одном пространстве имён."""
    out: list[str] = []
    for line in text.splitlines():
        if _SRC_IMPORT.match(line):
            continue
        out.append(line)
    return "\n".join(out)


def patch_paths(text: str) -> str:
    """Подменяет пути репозитория на константы ноутбука."""
    repl = [
        ("PROJECT_ROOT", "NOTEBOOK_ROOT"),
        ("MANIFEST_PATH", "UCR_MANIFEST_PATH"),
        ("UCR_DIR", "UCR_DATA_DIR"),
        ("RESULTS_DIR", "NOTEBOOK_SCRATCH"),
        ("CHECKPOINTS_DIR", "CHECKPOINT_DIR"),
        ("OUT_PATH", "MOMENT_OUT_PATH"),
    ]
    for old, new in repl:
        text = text.replace(old, new)
    return text


def load_src(name: str) -> str:
    """Читает src/<name>.py и готовит текст для ячейки ноутбука."""
    path = ROOT / "src" / (name if name.endswith(".py") else f"{name}.py")
    text = path.read_text(encoding="utf-8")
    text = strip_src_imports(text)
    text = patch_paths(text)
    return text


def bundle_block(names: list[str]) -> str:
    """Склеивает несколько модулей в один блок кода."""
    parts = [f"# --- модуль {n} ---\n{load_src(n)}" for n in names]
    return "\n\n".join(parts)


def notebook_config_dict() -> dict:
    """Конфиг прогона как в results/run_config.json (параметры протокола)."""
    cfg_path = ROOT / "results" / "run_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    return cfg


def manifest_list() -> list[dict]:
    """Манифест восьми рядов UCR для константы в ноутбуке."""
    return json.loads(
        (ROOT / "data" / "ucr_selected_manifest.json").read_text(encoding="utf-8")
    )