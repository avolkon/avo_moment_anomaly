# Фрагмент для ячейки ноутбука: загрузка UCR и .out (вставляется builder'ом).
# @title Загрузка данных UCR и файла .out туториала MOMENT

ARCHIVE_URL = (
    "https://www.cs.ucr.edu/~eamonn/time_series_data_2018/"
    "UCR_TimeSeriesAnomalyDatasets2021.zip"
)
ARCHIVE_MIRROR_URL = ARCHIVE_URL  # запасной URL (тот же хост, повтор попытки)
ARCHIVE_SHA256 = (
    "ac4b991c701e620ae9cc5ebd57ae45593a36cc9c0b6ed5e3c4b7e466cf4783d4"
)
ZIP_INNER_PREFIX = (
    "AnomalyDatasets_2021/UCR_TimeSeriesAnomalyDatasets2021/"
    "FilesAreInHere/UCR_Anomaly_FullData/"
)
OUT_BASENAME = "198_UCR_Anomaly_tiltAPB2_50000_124159_124985.out"
OUT_URL_PRIMARY = (
    "https://github.com/moment-timeseries-foundation-model/moment/"
    "raw/main/data/" + OUT_BASENAME
)
OUT_URL_MIRROR = (
    "https://raw.githubusercontent.com/moment-timeseries-foundation-model/"
    f"moment/{MOMENT_COMMIT}/data/" + OUT_BASENAME
)


def _sha256_file(path: Path) -> str:
    """Считает sha256 локального файла блоками."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _http_download(url: str, dest: Path, timeout: float = 120.0) -> None:
    """Скачивает URL в dest с таймаутом (urllib)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "avo-standalone-notebook/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    dest.write_bytes(data)


def _try_download(urls: list[str], dest: Path, attempts: int = 3) -> str:
    """Пробует URL по очереди; возвращает метку источника."""
    last_err: Exception | None = None
    for label, url in urls:
        for _ in range(attempts):
            try:
                _http_download(url, dest)
                return label
            except Exception as exc:
                last_err = exc
                time.sleep(2.0)
    raise RuntimeError(f"не удалось скачать {dest.name}: {last_err}")


def _extract_txt_from_zip(zip_path: Path, entry: dict) -> None:
    """Извлекает один txt из архива UCR."""
    dest = UCR_DATA_DIR / entry["file"]
    if dest.is_file():
        if _sha256_file(dest) == entry["sha256"]:
            return
    with zipfile.ZipFile(zip_path) as zf:
        member = ZIP_INNER_PREFIX + entry["file"]
        dest.write_bytes(zf.read(member))


def _prompt_manual_missing(missing: list[str]) -> None:
    """Просит пользователя загрузить файлы вручную (Colab или DATA_DIR)."""
    # Ручной резерв: upload в Colab или копирование в DATA_DIR.
    print("Не удалось получить файлы автоматически. Нужны:")
    for name in missing:
        print("  -", name)
    print(f"Положите их в {DATA_DIR} (или в zip) и повторите ячейку.")
    if IN_COLAB:
        from google.colab import files

        print("Загрузите zip с файлами или отдельные файлы:")
        uploaded = files.upload()
        for fname, data in uploaded.items():
            path = DATA_DIR / fname
            path.write_bytes(data)
            if fname.endswith(".zip"):
                with zipfile.ZipFile(path) as zf:
                    zf.extractall(DATA_DIR)
    else:
        print(
            "Вне Colab: скопируйте файлы в",
            DATA_DIR,
            "и запустите ячейку снова.",
        )


def _verify_manifest_row(entry: dict, path: Path) -> bool:
    """Проверяет sha256 одного файла манифеста."""
    if not path.is_file():
        return False
    return _sha256_file(path) == entry["sha256"]


def _dataset_targets() -> tuple[list, Path, dict, Path]:
    """Список целей загрузки (8 txt + .out), zip и пути."""
    # Девять файлов: восемь txt из манифеста и один .out MOMENT.
    out_entry = {
        "file": OUT_BASENAME,
        "sha256": OUT_FILE_SHA256,
        "kind": "moment_out",
    }
    targets: list[tuple[dict, Path, list[tuple[str, str]]]] = []
    zip_path = DATA_DIR / "UCR_TimeSeriesAnomalyDatasets2021.zip"
    for entry in UCR_MANIFEST:
        targets.append(
            (
                entry,
                UCR_DATA_DIR / entry["file"],
                [
                    ("archive", ARCHIVE_URL),
                    ("archive_mirror", ARCHIVE_MIRROR_URL),
                ],
            )
        )
    out_path = MOMENT_OUT_PATH
    targets.append(
        (
            out_entry,
            out_path,
            [
                ("moment_github", OUT_URL_PRIMARY),
                ("moment_pin", OUT_URL_MIRROR),
            ],
        )
    )
    return targets, zip_path, out_entry, out_path


def _auto_download_datasets(
    targets: list,
    zip_path: Path,
    out_entry: dict,
    out_path: Path,
    rows: list[dict],
) -> None:
    """Скачивает архив UCR и .out, извлекает txt при необходимости."""
    # Сеть: основной URL, зеркало и повторные попытки в _try_download.
    need_zip = any(
        not _verify_manifest_row(e, p)
        for e, p, _ in targets
        if e.get("kind") != "moment_out"
    )
    if need_zip and (
        not zip_path.is_file()
        or _sha256_file(zip_path) != ARCHIVE_SHA256
    ):
        src = _try_download(
            [("archive", ARCHIVE_URL), ("mirror", ARCHIVE_MIRROR_URL)],
            zip_path,
        )
        rows.append(
            {
                "file": zip_path.name,
                "source": src,
                "bytes": zip_path.stat().st_size,
                "sha256_ok": _sha256_file(zip_path) == ARCHIVE_SHA256,
            }
        )
    if zip_path.is_file():
        for entry in UCR_MANIFEST:
            _extract_txt_from_zip(zip_path, entry)
    if not _verify_manifest_row(out_entry, out_path):
        src = _try_download(
            [
                ("moment_github", OUT_URL_PRIMARY),
                ("moment_pin", OUT_URL_MIRROR),
            ],
            out_path,
        )
        rows.append(
            {
                "file": out_entry["file"],
                "source": src,
                "bytes": out_path.stat().st_size,
                "sha256_ok": _verify_manifest_row(out_entry, out_path),
            }
        )


def _resolve_missing_files(targets: list, rows: list[dict]) -> None:
    """Ручная загрузка или ошибка, если sha256 не совпали."""
    # После ручной загрузки повторно сверяем все девять путей.
    missing = [
        entry["file"]
        for entry, path, _ in targets
        if not _verify_manifest_row(entry, path)
    ]
    if not missing:
        return
    _prompt_manual_missing(missing)
    missing = [
        e["file"]
        for e, p, _ in targets
        if not _verify_manifest_row(e, p)
    ]
    if missing:
        raise FileNotFoundError(
            "После ручной загрузки всё ещё нет: " + ", ".join(missing)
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


def _dataset_status_dataframe(
    targets: list, rows: list[dict]
) -> pd.DataFrame:
    """Итоговая таблица по всем девяти файлам."""
    # Итог для ячейки: source, bytes и sha256_ok по каждому файлу.
    final_rows: list[dict] = []
    for entry, path, _ in targets:
        ok = _verify_manifest_row(entry, path)
        prior = [r for r in rows if r.get("file") == entry["file"]]
        if prior:
            source = prior[-1]["source"]
        else:
            source = "cache" if ok else "missing"
        final_rows.append(
            {
                "file": entry["file"],
                "source": source,
                "bytes": path.stat().st_size if path.is_file() else 0,
                "sha256_ok": ok,
            }
        )
    return pd.DataFrame(final_rows)


def ensure_dataset_files(
    force_manual: bool = False,
    simulate_skip_network: bool = False,
) -> pd.DataFrame:
    """Загружает 8 txt и .out; кэширует проверенные файлы.

    Параметры:
        force_manual: не ходить в сеть, только проверка DATA_DIR.
        simulate_skip_network: для dry-run теста ручного пути.
    Возвращает:
        Таблицу статуса загрузки.
    """
    UCR_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MOMENT_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    # Кэш: уже проверенные файлы не перекачиваем.
    targets, zip_path, out_entry, out_path = _dataset_targets()

    if not force_manual and not simulate_skip_network:
        _auto_download_datasets(
            targets, zip_path, out_entry, out_path, rows
        )
    else:
        for entry, path, _ in targets:
            if _verify_manifest_row(entry, path) and not any(
                r.get("file") == entry["file"] for r in rows
            ):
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