"""Воспроизводимая загрузка рядов UCR Anomaly Archive 2021 для проекта avo_moment_anomaly.

Скачивает официальный архив UCR_TimeSeriesAnomalyDatasets2021.zip (184 066 400 байт),
проверяет его sha256, извлекает ряды из ucr_selected_manifest.json в data/ucr_anomaly/
и сверяет sha256 каждого файла.

Запуск:
    python data/download_data.py                 # скачать архив и извлечь ряды
    python data/download_data.py --zip path.zip  # использовать уже скачанный архив
    python data/download_data.py --verify-only   # только проверить файлы в data/ucr_anomaly/
"""

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ARCHIVE_URL = (
    "https://www.cs.ucr.edu/~eamonn/time_series_data_2018/"
    "UCR_TimeSeriesAnomalyDatasets2021.zip"
)
ARCHIVE_SHA256 = "ac4b991c701e620ae9cc5ebd57ae45593a36cc9c0b6ed5e3c4b7e466cf4783d4"
INNER_DIR = (
    "AnomalyDatasets_2021/UCR_TimeSeriesAnomalyDatasets2021/"
    "FilesAreInHere/UCR_Anomaly_FullData/"
)
DATA_DIR = Path(__file__).resolve().parent
OUT_DIR = DATA_DIR / "ucr_anomaly"
MANIFEST = DATA_DIR / "ucr_selected_manifest.json"


def sha256_of(path: Path) -> str:
    """Считает sha256 файла блоками, чтобы не держать архив в памяти."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(entries: list[dict]) -> bool:
    """Проверяет наличие и sha256 всех рядов из манифеста; печатает отчёт."""
    ok = True
    for entry in entries:
        path = OUT_DIR / entry["file"]
        if not path.exists():
            print(f"НЕТ ФАЙЛА  {entry['file']}")
            ok = False
            continue
        actual = sha256_of(path)
        status = "OK" if actual == entry["sha256"] else "SHA256 НЕ СОВПАЛ"
        ok &= actual == entry["sha256"]
        print(f"{status:<16} {entry['file']}")
    return ok


def main() -> int:
    """Скачивает архив (при необходимости), извлекает выбранные ряды и сверяет их."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=None)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    entries = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if args.verify_only:
        return 0 if verify(entries) else 1

    # Архив: локальный путь или загрузка с официальной страницы UCR
    zip_path = args.zip or DATA_DIR / "UCR_TimeSeriesAnomalyDatasets2021.zip"
    if not zip_path.exists():
        print(f"Скачиваю {ARCHIVE_URL} ...")
        urllib.request.urlretrieve(ARCHIVE_URL, zip_path)
    if sha256_of(zip_path) != ARCHIVE_SHA256:
        print("sha256 архива не совпал с зафиксированным значением", file=sys.stderr)
        return 1

    # Извлекаем только ряды из манифеста, без структуры каталогов архива
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        for entry in entries:
            data = archive.read(INNER_DIR + entry["file"])
            (OUT_DIR / entry["file"]).write_bytes(data)
    return 0 if verify(entries) else 1


if __name__ == "__main__":
    sys.exit(main())
