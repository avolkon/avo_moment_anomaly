# @title Загрузка: проверка sha256 и скачивание файлов
def _sha256_file(path: Path) -> str:
    """Считает sha256 локального файла блоками."""
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()

def _http_download(url: str, dest: Path, timeout: float=120.0) -> None:
    """Скачивает URL в dest с таймаутом (urllib)."""
    req = urllib.request.Request(url, headers={'User-Agent': 'avo-standalone-notebook/1.0'})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)

def _try_download(urls: list[str], dest: Path, attempts: int=3) -> str:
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
    raise RuntimeError(f'не удалось скачать {dest.name}: {last_err}')

def _extract_txt_from_zip(zip_path: Path, entry: dict) -> None:
    """Извлекает один txt из архива UCR."""
    dest = UCR_DATA_DIR / entry['file']
    if dest.is_file():
        if _sha256_file(dest) == entry['sha256']:
            return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        member = ZIP_INNER_PREFIX + entry['file']
        dest.write_bytes(zf.read(member))

def _prompt_manual_missing(missing: list[str]) -> None:
    """Просит пользователя загрузить файлы вручную (Colab или DATA_DIR)."""
    print('Не удалось получить файлы автоматически. Нужны:')
    for name in missing:
        print('  -', name)
    print(f'Положите их в {DATA_DIR} (или в zip) и повторите ячейку.')
    if IN_COLAB:
        from google.colab import files
        print('Загрузите zip с файлами или отдельные файлы:')
        uploaded = files.upload()
        for fname, data in uploaded.items():
            path = DATA_DIR / fname
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            if fname.endswith('.zip'):
                with zipfile.ZipFile(path) as zf:
                    zf.extractall(DATA_DIR)
    else:
        print('Вне Colab: скопируйте файлы в', DATA_DIR, 'и запустите ячейку снова.')

def _verify_manifest_row(entry: dict, path: Path) -> bool:
    """Проверяет sha256 одного файла манифеста."""
    if not path.is_file():
        return False
    return _sha256_file(path) == entry['sha256']

def _dataset_targets() -> tuple[list, Path, dict, Path]:
    """Список целей загрузки (8 txt + .out), zip и пути."""
    out_entry = {'file': OUT_BASENAME, 'sha256': OUT_FILE_SHA256, 'kind': 'moment_out'}
    targets: list[tuple[dict, Path, list[tuple[str, str]]]] = []
    zip_path = DATA_DIR / 'UCR_TimeSeriesAnomalyDatasets2021.zip'
    for entry in iter_ucr_manifest_entries():
        targets.append((
            entry,
            UCR_DATA_DIR / entry["file"],
            [("archive", ARCHIVE_URL), ("archive_mirror", ARCHIVE_MIRROR_URL)],
        ))
    out_path = MOMENT_OUT_PATH
    targets.append((out_entry, out_path, [('moment_github', OUT_URL_PRIMARY), ('moment_pin', OUT_URL_MIRROR)]))
    return (targets, zip_path, out_entry, out_path)

def _auto_download_datasets(targets: list, zip_path: Path, out_entry: dict, out_path: Path, rows: list[dict]) -> None:
    """Скачивает архив UCR и .out, извлекает txt при необходимости."""
    need_zip = any((not _verify_manifest_row(e, p) for e, p, _ in targets if e.get('kind') != 'moment_out'))
    if need_zip and (not zip_path.is_file() or _sha256_file(zip_path) != ARCHIVE_SHA256):
        src = _try_download([('archive', ARCHIVE_URL), ('mirror', ARCHIVE_MIRROR_URL)], zip_path)
        rows.append({'file': zip_path.name, 'source': src, 'bytes': zip_path.stat().st_size, 'sha256_ok': _sha256_file(zip_path) == ARCHIVE_SHA256})
    if zip_path.is_file():
        for entry in iter_ucr_manifest_entries():
            _extract_txt_from_zip(zip_path, entry)
    if not _verify_manifest_row(out_entry, out_path):
        src = _try_download([('moment_github', OUT_URL_PRIMARY), ('moment_pin', OUT_URL_MIRROR)], out_path)
        rows.append({'file': out_entry['file'], 'source': src, 'bytes': out_path.stat().st_size, 'sha256_ok': _verify_manifest_row(out_entry, out_path)})

def _resolve_missing_files(targets: list, rows: list[dict]) -> None:
    """Ручная загрузка или ошибка, если sha256 не совпали."""
    missing = [entry['file'] for entry, path, _ in targets if not _verify_manifest_row(entry, path)]
    if not missing:
        return
    _prompt_manual_missing(missing)
    missing = [e['file'] for e, p, _ in targets if not _verify_manifest_row(e, p)]
    if missing:
        raise FileNotFoundError('После ручной загрузки всё ещё нет: ' + ', '.join(missing))
    for entry, path, _ in targets:
        rows.append({'file': entry['file'], 'source': 'manual', 'bytes': path.stat().st_size, 'sha256_ok': True})

def _dataset_status_dataframe(targets: list, rows: list[dict]) -> pd.DataFrame:
    """Итоговая таблица по всем девяти файлам."""
    final_rows: list[dict] = []
    for entry, path, _ in targets:
        ok = _verify_manifest_row(entry, path)
        prior = [r for r in rows if r.get('file') == entry['file']]
        if prior:
            source = prior[-1]['source']
        else:
            source = 'cache' if ok else 'missing'
        final_rows.append({'file': entry['file'], 'source': source, 'bytes': path.stat().st_size if path.is_file() else 0, 'sha256_ok': ok})
    return pd.DataFrame(final_rows)
