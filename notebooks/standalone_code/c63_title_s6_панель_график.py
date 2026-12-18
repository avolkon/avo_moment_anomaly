# @title §6: таблица панели и столбчатый график AUC-PR
show_df(NOTEBOOK_ARTIFACTS['metrics_panel'], 'Панель AUC-PR')
show_df(NOTEBOOK_ARTIFACTS['significance'], 'Значимость (Holm)')
show_df(NOTEBOOK_ARTIFACTS['sensitivity_loo'], 'Leave-one-out')
plot_panel_aucpr_bars(NOTEBOOK_ARTIFACTS['metrics_panel'])
plt.show()
