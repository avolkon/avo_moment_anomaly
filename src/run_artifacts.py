"""Очистка results/, манифест прогона, сводка тайминга."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT, RESULTS_DIR


def _utc_iso(ts: float | None = None) -> str:
    """ISO-время UTC для полей run_start_utc / run_end_utc в сводке бюджета."""
    if ts is None:
        return datetime.now(timezone.utc).isoformat()
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def clear_results_dir(
    results_dir: Path | None = None,
    preserve: frozenset[str] | None = None,
) -> None:
    """Удаляет артефакты прогонов; сохраняет run_config.json и .gitkeep."""
    # Обход results/: файлы и подкаталоги, кроме имён из preserve.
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
        # Удаляем csv/npz старых прогонов; конфиг и оценка бюджета — в save.
        if p.is_file():
            p.unlink()
        elif p.is_dir():
            import shutil

            shutil.rmtree(p)


def git_commit_hash() -> str:
    """Текущий коммит git или unknown."""
    # Для run_manifest: привязка артефактов к ревизии репозитория.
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
    # Рекурсивный список для аудита после прогона.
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
    # Снимок results/: хэш конфига, git и перечень файлов с mtime.
    manifest = {
        "config_sha256": config_sha256,
        "git_commit": git_commit_hash(),
        "run_start_utc": run_start_utc,
        "run_end_utc": run_end_utc,
        "aux_failed_groups": aux_failed_groups or [],
        "files": list_result_files(results_dir),
    }
    path = results_dir / "run_manifest.json"
    # UTF-8 JSON для воспроизводимости путей и вспомогательных полей.
    path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return path


def read_budget_estimate_seconds(results_dir: Path | None = None) -> float:
    """Секунды полного прогона из run_budget_estimate.csv (строка TOTAL)."""
    results_dir = results_dir or RESULTS_DIR
    import csv

    est_path = results_dir / "run_budget_estimate.csv"
    if not est_path.is_file():
        return 0.0
    # Строка stage=TOTAL — суммарная оценка из run_budget_estimate.
    with open(est_path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in reversed(rows):
        if row.get("stage") == "TOTAL":
            return float(row["seconds_est"])
    # Запасной вариант: последняя строка, если TOTAL не помечена.
    if rows:
        return float(rows[-1].get("seconds_est", 0))
    return 0.0


def ensure_run_budget_summary_estimate(
    results_dir: Path | None = None,
) -> None:
    """Оценка времени из CSV в run_budget_summary.json (до прогона)."""
    # estimate из CSV и запас run_budget_min с коэффициентом 1.3.
    results_dir = results_dir or RESULTS_DIR
    estimate_seconds = read_budget_estimate_seconds(results_dir)
    if estimate_seconds <= 0:
        return
    estimate_minutes = estimate_seconds / 60.0
    import math

    run_budget_min = int(math.ceil(estimate_minutes * 1.3 / 5.0) * 5)
    summary_path = results_dir / "run_budget_summary.json"
    summary: dict[str, Any] = {}
    # Не затираем поля фактического прогона, если файл уже есть.
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["estimate_seconds"] = estimate_seconds
    summary["estimate_minutes"] = estimate_minutes
    summary["run_budget_min"] = summary.get("run_budget_min", run_budget_min)
    summary["total_seconds"] = estimate_seconds
    summary["total_minutes"] = estimate_minutes
    # Записываем только оценку, если полного прогона ещё не было.
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def update_run_budget_summary_actual(
    actual_seconds: float,
    run_start_utc: str,
    run_end_utc: str,
    estimate_seconds: float | None = None,
    results_dir: Path | None = None,
) -> None:
    """Дополняет run_budget_summary.json фактическим временем прогона."""
    # Фактические секунды и метки UTC поверх существующей оценки.
    results_dir = results_dir or RESULTS_DIR
    ensure_run_budget_summary_estimate(results_dir)
    summary_path = results_dir / "run_budget_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    # Факт wall-time и UTC-метки поверх полей estimate_*.
    summary["actual_seconds"] = actual_seconds
    summary["actual_minutes"] = actual_seconds / 60.0
    summary["run_start_utc"] = run_start_utc
    summary["run_end_utc"] = run_end_utc
    est = (
        estimate_seconds
        if estimate_seconds is not None
        else read_budget_estimate_seconds(results_dir)
    )
    if est > 0:
        # Сохраняем оценку в summary даже после фактического прогона.
        summary["estimate_seconds"] = float(est)
        summary["estimate_minutes"] = float(est) / 60.0
        summary["total_seconds"] = float(est)
        summary["total_minutes"] = float(est) / 60.0
    if "run_budget_min" not in summary:
        import math

        summary["run_budget_min"] = int(
            math.ceil((summary.get("estimate_minutes", 0) or 0) * 1.3 / 5.0)
            * 5
        )
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
