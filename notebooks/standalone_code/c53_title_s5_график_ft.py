# @title §5: график скора FT на тесте
sc = NOTEBOOK_ARTIFACTS["moment_test_scores_198"]
plot_moment_scores_test(
    ctx_198["values"],
    sc["ft_se"],
    ctx_198["splits"]["test"],
    ctx_198["labels"],
    ctx_198["series"].anomaly,
    float(sc["tau_ft"]),
    "FT SE",
)
plt.show()
