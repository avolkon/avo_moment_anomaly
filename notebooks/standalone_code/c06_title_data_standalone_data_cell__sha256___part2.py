# @title Загрузка: проверка sha256 и скачивание файлов (продолжение)
def _dataset_status_dataframe(targets: list, rows: list[dict]) -> pd.DataFrame:
    """Итоговая таблица по всем девяти файлам."""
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
