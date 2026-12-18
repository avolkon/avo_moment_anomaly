# @title §2: формы тензоров окон на fit, val и test
df_win = window_tensor_summary_198()
show_df(df_win, "Окна длины 512 на ряде 198")
assert float(df_win["input_mask_mean_frac"].min()) == 1.0
print("Маски input_mask единичные: паддинга нет на fit, val и test.")
