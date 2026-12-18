# @title §5: сравнение FT и ZS на тесте 198
metrics_moment = NOTEBOOK_ARTIFACTS["metrics_main"]
cols = [
    "method",
    "tau",
    "auc_pr",
    "auc_roc",
    "precision",
    "recall",
    "f1",
    "adj_best_f1",
]
sub = metrics_moment[
    metrics_moment["method"].astype(str).str.contains("MOMENT")
][cols]
show_df(sub, "ZS и FT на тесте 198")
