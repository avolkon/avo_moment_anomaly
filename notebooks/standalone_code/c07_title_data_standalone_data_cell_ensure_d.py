# @title Загрузка: таблица статуса девяти файлов
def _find_file_under(root: Path, basename: str) -> Path | None:
    """Ищет basename под root."""
    for candidate in root.rglob(basename):
        if candidate.is_file():
            return candidate
    return None


def _relocate_by_name(basename: str, dest: Path) -> None:
    """Копирует файл из DATA_DIR в dest, если найден."""
    found = _find_file_under(DATA_DIR, basename)
    if found is None or found.resolve() == dest.resolve():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(found.read_bytes())


def _extract_ucr_zip(zip_path: Path) -> None:
    """Извлекает txt панели из архива UCR."""
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        for entry in iter_ucr_manifest_entries():
            dest = UCR_DATA_DIR / entry["file"]
            member = ZIP_INNER_PREFIX + entry["file"]
            if member in names:
                blob = zf.read(member)
            else:
                alt = [n for n in names if n.endswith(entry["file"])]
                if not alt:
                    continue
                blob = zf.read(alt[0])
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(blob)


def _ingest_manual_file(fname: str, data: bytes) -> None:
    """Кладёт загруженный файл в moment_tutorial / ucr_anomaly или zip."""
    if fname.endswith(".out") or fname == OUT_BASENAME:
        MOMENT_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        MOMENT_OUT_PATH.write_bytes(data)
        return
    if fname.endswith(".txt"):
        (UCR_DATA_DIR / fname).parent.mkdir(parents=True, exist_ok=True)
        (UCR_DATA_DIR / fname).write_bytes(data)
        return
    path = DATA_DIR / fname
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    if fname.endswith(".zip"):
        arch = DATA_DIR / "UCR_TimeSeriesAnomalyDatasets2021.zip"
        if _sha256_file(path) == ARCHIVE_SHA256:
            path.replace(arch)
            _extract_ucr_zip(arch)
        else:
            _extract_ucr_zip(path)


def _prompt_manual_missing(missing: list[str]) -> None:
    """Ручная загрузка с раскладкой по UCR_DATA_DIR и moment_tutorial."""
    print("Не удалось получить файлы автоматически. Нужны:")
    for name in missing:
        print("  -", name)
    print(f"txt → {UCR_DATA_DIR}, .out → {MOMENT_OUT_PATH.parent}")
    if IN_COLAB:
        from google.colab import files

        uploaded = files.upload()
        for fname, data in uploaded.items():
            _ingest_manual_file(fname, data)
    else:
        print("Вне Colab: положите файлы в", DATA_DIR)
    for name in missing:
        if name.endswith(".out"):
            _relocate_by_name(name, MOMENT_OUT_PATH)
        else:
            _relocate_by_name(name, UCR_DATA_DIR / name)


def _resolve_missing_files(targets: list, rows: list[dict]) -> None:
    """Ручная загрузка или ошибка, если sha256 не совпали."""
    missing = [
        entry["file"]
        for entry, path, _ in targets
        if not _verify_manifest_row(entry, path)
    ]
    if not missing:
        return
    _prompt_manual_missing(missing)
    missing = [
        e["file"] for e, p, _ in targets if not _verify_manifest_row(e, p)
    ]
    if missing:
        raise FileNotFoundError(
            "После ручной загрузки всё ещё нет: " + ", ".join(missing),
        )
    for entry, path, _ in targets:
        rows.append(
            {
                "file": entry["file"],
                "source": "manual",
                "bytes": path.stat().st_size,
                "sha256_ok": True,
            }
        )


def ensure_dataset_files(force_manual: bool = False) -> pd.DataFrame:
    """Загружает 8 txt и .out; кэширует проверенные файлы."""
    rows: list[dict] = []
    targets, zip_path, out_entry, out_path = _dataset_targets()
    if not force_manual:
        _auto_download_datasets(
            targets,
            zip_path,
            out_entry,
            out_path,
            rows,
        )
    else:
        for entry, path, _ in targets:
            if _verify_manifest_row(entry, path):
                rows.append(
                    {
                        "file": entry["file"],
                        "source": "cache",
                        "bytes": path.stat().st_size,
                        "sha256_ok": True,
                    }
                )
    _resolve_missing_files(targets, rows)
    df = _dataset_status_dataframe(targets, rows)
    print("Итоговая таблица (9 файлов):")
    show_df(df)
    if not df["sha256_ok"].all():
        bad = df.loc[~df["sha256_ok"], "file"].tolist()
        raise FileNotFoundError("Не прошли sha256: " + ", ".join(bad))
    return df


DATA_STATUS = ensure_dataset_files(force_manual=FORCE_MANUAL_DATA)
