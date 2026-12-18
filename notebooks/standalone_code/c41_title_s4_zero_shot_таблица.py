# @title §4: таблица метрик zero-shot
metrics_zs = NOTEBOOK_ARTIFACTS["metrics_main"]
zs_row = metrics_zs[
    metrics_zs["method"].astype(str).str.contains("zero_shot")
].iloc[0]
show_df(pd.DataFrame([zs_row]), "Zero-shot на тесте 198")
