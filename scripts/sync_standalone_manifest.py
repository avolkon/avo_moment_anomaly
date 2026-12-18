#!/usr/bin/env python3
"""Синхронизация notebooks/standalone_manifest.json с утверждёнными markdown-текстами."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MANIFEST = ROOT / "notebooks" / "standalone_manifest.json"

LIB_INTRO = (
    "Ниже — функции бейзлайнов B0–B2, расширенного сравнения, "
    "статистики по панели и вспомогательных проверок раздела 7."
)
RUNTIME_INTRO = (
    "Следующая ячейка накапливает длительности операций в "
    "`NOTEBOOK_ARTIFACTS['timing_ops']` без записи файлов на диск."
)
RUNTIME_HELPERS_INTRO = (
    "Здесь заданы артефакты ноутбука, `show_df`, графики fine-tuning "
    "и запись extended-таблиц только в память."
)
STAGES_INTRO = (
    "Далее — `NotebookRun` и этапы `nb_stage3_baselines` … "
    "`nb_stage8_finalize`, связывающие разделы 3–8 в один прогон."
)

TITLE_TO_INTRO = (
    ("s3_title", "s3_intro"),
    ("s4_title", "s4_intro"),
    ("s5_title", "s5_intro"),
    ("s6_title", "s6_intro"),
    ("s7_title", "s7_intro"),
    ("s8_title", "s8_intro"),
)


def main() -> int:
    from scripts.standalone_markdown import (
        S1_CONCLUSIONS,
        S1_INTRO,
        S2_CONCLUSIONS,
        S2_INTRO,
    )
    from scripts.standalone_user_markdown import S0_TITLE, USER_MARKDOWN

    spec = json.loads(MANIFEST.read_text(encoding="utf-8"))
    texts: dict[str, str] = dict(spec.get("markdown_texts", {}))

    texts["s0_title"] = S0_TITLE
    texts["s1_intro"] = S1_INTRO
    texts["s1_conclusions"] = S1_CONCLUSIONS
    texts["s2_intro"] = S2_INTRO
    texts["s2_conclusions"] = S2_CONCLUSIONS
    texts.update(USER_MARKDOWN)

    for old, new in TITLE_TO_INTRO:
        texts.pop(old, None)

    texts["lib_intro"] = LIB_INTRO
    texts["runtime_intro"] = RUNTIME_INTRO
    texts["runtime_helpers_intro"] = RUNTIME_HELPERS_INTRO
    texts["stages_intro"] = STAGES_INTRO

    cells: list[dict[str, str]] = list(spec["cells"])
    for entry in cells:
        key = entry.get("markdown")
        if not key:
            continue
        for old, new in TITLE_TO_INTRO:
            if key == old:
                entry["markdown"] = new
                break

    insert_at: int | None = None
    for i, entry in enumerate(cells):
        if entry.get("code") == "c49_title_7_сетка_и_working_point.py":
            insert_at = i + 1
            break
    if insert_at is None:
        raise SystemExit("c49 code cell not found in manifest")
    if not (insert_at < len(cells) and cells[insert_at].get("markdown") == "s7a_conclusions"):
        cells.insert(insert_at, {"markdown": "s7a_conclusions"})

    spec["markdown_texts"] = texts
    spec["cells"] = cells
    MANIFEST.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Updated {MANIFEST} markdown keys={len(texts)} cells={len(cells)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())