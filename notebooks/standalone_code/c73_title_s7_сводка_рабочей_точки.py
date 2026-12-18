# @title §7: сводка рабочей точки и вспомогательных таблиц
t1 = time.perf_counter()
if dry_run:
    NOTEBOOK_ARTIFACTS["working_point"] = pd.DataFrame(s7_working)
    NOTEBOOK_ARTIFACTS["extended_auxiliary"] = pd.DataFrame()
else:
    finalize_auxiliary_outputs(s7_working, s7_extended)
    if s7_selected_rows:
        enrich_working_point_section7(s7_selected_rows)
timing_rows.append(
    {"stage": "section7_auxiliary", "seconds": time.perf_counter() - t1}
)
show_df(
    NOTEBOOK_ARTIFACTS.get("working_point", pd.DataFrame()),
    "Рабочая точка и ориентиры §7",
)
ext = NOTEBOOK_ARTIFACTS.get("extended_auxiliary")
if isinstance(ext, pd.DataFrame) and len(ext):
    show_df(ext.head(20), "Вспомогательные строки §7 (первые 20)")
