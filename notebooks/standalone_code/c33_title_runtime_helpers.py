# @title runtime: helpers
def enrich_working_point_section7(_results_dir_unused, selected_rows):
    '''Добавляет выбранную рабочую точку раздела 7 в working_point.'''
    wp = NOTEBOOK_ARTIFACTS.get("working_point")
    if wp is None or not selected_rows:
        return
    if not isinstance(wp, pd.DataFrame):
        wp = pd.DataFrame(wp)
    if "metric_role" not in wp.columns:
        wp["metric_role"] = "auxiliary"
    wp.loc[wp["variant"] == "reference_baseline_se_valmax", "metric_role"] = (
        "baseline_se_valmax_main_protocol"
    )
    extras = []
    for row in selected_rows:
        extras.append({
            "variant": "section7_selected_working_point",
            "method": row.get("method"),
            "role": "working_point_section7",
            "metric_role": "primary_section7_selection",
            "score_kind": row.get("score_kind"),
            "threshold_rule": row.get("threshold_rule"),
        })
    NOTEBOOK_ARTIFACTS["working_point"] = pd.concat(
        [wp, pd.DataFrame(extras)], ignore_index=True
    )

def flush_append(path=None) -> None:
    """Копит timing_ops в NOTEBOOK_ARTIFACTS."""
    df = dataframe()
    if df.empty:
        return
    prev = NOTEBOOK_ARTIFACTS.get('timing_ops')
    if prev is None:
        NOTEBOOK_ARTIFACTS['timing_ops'] = df.copy()
    else:
        NOTEBOOK_ARTIFACTS['timing_ops'] = pd.concat([prev, df], ignore_index=True)

def _write_group_csv(_results_dir_unused, group, rows):
    '''Копит extended_* в NOTEBOOK_ARTIFACTS.'''
    NOTEBOOK_ARTIFACTS[f"extended_{group}"] = pd.DataFrame(rows)

def _load_manifest() -> dict[int, dict]:
    """Индекс строк манифеста UCR по id."""
    return {int(r['id']): r for r in UCR_MANIFEST}

def plot_ft_history(csv_path=None):
    '''График train_loss и val_mse из ft_history.'''
    hist = NOTEBOOK_ARTIFACTS.get("ft_history")
    if hist is None:
        print("Нет ft_history")
        return
    df = hist if isinstance(hist, pd.DataFrame) else pd.DataFrame(hist)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(df["epoch"], df["train_loss"])
    ax[1].plot(df["epoch"], df["val_mse"])
    ax[0].set_title("train_loss")
    ax[1].set_title("val_mse")
