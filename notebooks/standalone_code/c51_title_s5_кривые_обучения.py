# @title §5: кривые train loss и val MSE по эпохам
plot_ft_history()
plt.show()
hist = NOTEBOOK_ARTIFACTS.get('ft_history')
if hist is not None:
    print('Лог обучения FT (эпохи, train_loss, val_mse):')
    show_df(hist if isinstance(hist, pd.DataFrame) else pd.DataFrame(hist))
