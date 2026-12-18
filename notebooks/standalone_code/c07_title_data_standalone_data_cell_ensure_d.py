# @title data — standalone_data_cell_ensure_dataset_file
def ensure_dataset_files(force_manual: bool=False, simulate_skip_network: bool=False) -> pd.DataFrame:
    """Загружает 8 txt и .out; кэширует проверенные файлы.

    Параметры:
        force_manual: не ходить в сеть, только проверка DATA_DIR.
        simulate_skip_network: для dry-run теста ручного пути.
    Возвращает:
        Таблицу статуса загрузки.
    """
    rows: list[dict] = []
    targets, zip_path, out_entry, out_path = _dataset_targets()
    if not force_manual and (not simulate_skip_network):
        _auto_download_datasets(targets, zip_path, out_entry, out_path, rows)
    else:
        for entry, path, _ in targets:
            if _verify_manifest_row(entry, path) and (not any((r.get('file') == entry['file'] for r in rows))):
                rows.append({'file': entry['file'], 'source': 'cache', 'bytes': path.stat().st_size, 'sha256_ok': True})
    _resolve_missing_files(targets, rows)
    df = _dataset_status_dataframe(targets, rows)
    print('Итоговая таблица (9 файлов):')
    show_df(df)
    if not df['sha256_ok'].all():
        bad = df.loc[~df['sha256_ok'], 'file'].tolist()
        raise FileNotFoundError('Не прошли sha256: ' + ', '.join(bad))
    return df

DATA_STATUS = ensure_dataset_files(
    force_manual=FORCE_MANUAL_DATA,
    simulate_skip_network=SKIP_NETWORK,
)

