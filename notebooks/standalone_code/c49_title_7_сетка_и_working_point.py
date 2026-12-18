# @title §7: сетка и working point
keys = ("extended_selected", "working_point", "extended_auxiliary")
for k in keys:
    if k in NOTEBOOK_ARTIFACTS:
        show_df(NOTEBOOK_ARTIFACTS[k], k)
