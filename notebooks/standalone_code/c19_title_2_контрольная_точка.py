# @title §2: контрольная точка
control_randomness(CONFIG['seed'])
df_proto = run_protocol_checkpoints(
    "large", DEVICE, 32, int(CONFIG["seed"]), dry_run=DRY_RUN,
)
show_df(df_proto)
