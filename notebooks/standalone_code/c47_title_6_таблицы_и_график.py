# @title §6: таблицы и график
show_df(NOTEBOOK_ARTIFACTS["metrics_panel"])
show_df(NOTEBOOK_ARTIFACTS["significance"])
show_df(NOTEBOOK_ARTIFACTS["sensitivity_loo"])
plot_panel_aucpr_bars(NOTEBOOK_ARTIFACTS["metrics_panel"])
plt.show()
