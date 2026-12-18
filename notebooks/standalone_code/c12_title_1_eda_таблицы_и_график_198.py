# @title §1: EDA таблицы и график 198
show_df(eda_panel_summary_table(), 'Сводка')
show_df(eda_data_quality_table(), 'Качество')
ctx = prepare_series_context(198, main_series=True)
plot_series_198_splits(ctx['values'], ctx['labels'], ctx['series'].anomaly)
plt.show()
