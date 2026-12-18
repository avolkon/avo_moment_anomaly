# @title §2: запуск таблицы контрольной точки
print(collect_versions())
control_randomness(CONFIG["seed"])
df_proto = run_protocol_checkpoints(
    MODEL_RUNTIME_SIZE,
    DEVICE,
    32,
    int(CONFIG["seed"]),
    dry_run=DRY_RUN,
)
show_df(df_proto)
