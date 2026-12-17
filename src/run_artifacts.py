"""Очистка results/, манифест прогона, сводка тайминга."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT, RESULTS_DIR


def _utc_iso(ts: float | None = None) -> str:
    if ts is None:
        return datetime.now(timezone.utc).isoformat()
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def clear_results_dir(
    results_dir: Path | None = None,
    preserve: frozenset[str] | None = None,
) -> None:
    """Удаляет артефакты прошлых прогонов; сохраняет run_config.json и .gitkeep."""
    results_dir = results_dir or RESULTS_DIR
    preserve = preserve or frozenset(
        {
            "run_config.json",
            ".gitkeep",
            "run_budget_estimate.csv",
            "run_budget_summary.json",
        }
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    for p in results_dir.iterdir():
        if p.name in preserve:
            continue
        if p.is_file():
            p.unlink()
        elif p.is_dir():
            import shutil

            shutil.rmtree(p)


def git_commit_hash() -> str:
    """Текущий коммит git или unknown."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def list_result_files(results_dir: Path | None = None) -> list[dict[str, Any]]:
    """Список файлов в results/ с mtime UTC."""
    results_dir = results_dir or RESULTS_DIR
    rows = []
    for p in sorted(results_dir.rglob("*")):
        if p.is_file():
            rows.append(
                {
                    "path": str(p.relative_to(results_dir)),
                    "size_bytes": p.stat().st_size,
                    "mtime_utc": _utc_iso(p.stat().st_mtime),
                }
            )
    return rows


def write_run_manifest(
    config_sha256: str,
    run_start_utc: str,
    run_end_utc: str,
    aux_failed_groups: list[str] | None = None,
    results_dir: Path | None = None,
) -> Path:
    """Пишет run_manifest.json после полного прогона."""
    results_dir = results_dir or RESULTS_DIR
    manifest = {
        "config_sha256": config_sha256,
        "git_commit": git_commit_hash(),
        "run_start_utc": run_start_utc,
        "run_end_utc": run_end_utc,
        "aux_failed_groups": aux_failed_groups or [],
        "files": list_result_files(results_dir),
    }
    path = results_dir / "run_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def update_run_budget_summary_actual(
    actual_seconds: float,
    run_start_utc: str,
    run_end_utc: str,
    estimate_seconds: float | None = None,
    results_dir: Path | None = None,
) -> None:
    """Дополняет run_budget_summary.json фактическим временем прогона."""
    results_dir = results_dir or RESULTS_DIR
    summary_path = results_dir / "run_budget_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {}
    summary["actual_seconds"] = actual_seconds
    summary["actual_minutes"] = actual_seconds / 60.0
    summary["run_start_utc"] = run_start_utc
    summary["run_end_utc"] = run_end_utc
    if estimate_seconds is not None:
        summary["estimate_seconds"] = float(estimate_seconds)
        summary["total_seconds"] = float(estimate_seconds)
        summary["total_minutes"] = float(estimate_seconds) / 60.0
    if "run_budget_min" not in summary and summary.get("total_seconds"):
        import math

        summary["run_budget_min"] = int(
            math.ceil((summary["total_seconds"] / 60.0) * 1.3 / 5.0) * 5
        )
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")