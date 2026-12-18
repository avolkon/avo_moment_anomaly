# @title §1: EDA таблицы и график ряда 198
show_df(eda_panel_summary_table(), "Сводка")
show_df(eda_data_quality_table(), "Качество")
ctx_eda_198 = prepare_series_context(198, main_series=True)
plot_series_198_splits(
    ctx_eda_198["values"],
    ctx_eda_198["labels"],
    ctx_eda_198["series"].anomaly,
)
plt.show()
