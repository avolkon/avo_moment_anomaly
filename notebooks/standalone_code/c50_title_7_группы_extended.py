# @title §7: группы extended_*
skip = {
    "extended_selected",
    "extended_auxiliary",
    "extended_score_threshold",
}
for k, v in NOTEBOOK_ARTIFACTS.items():
    if not k.startswith("extended_") or k in skip:
        continue
    print(k)
    show_df(v)
