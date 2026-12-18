# @title §5: скор FT на test
ctx_nb_ft = NB_RUN.ctx
sc = NOTEBOOK_ARTIFACTS["moment_test_scores_198"]
plot_moment_scores_test(
    ctx_nb_ft["values"],
    sc["ft_se"],
    ctx_nb_ft["splits"]["test"],
    ctx_nb_ft["labels"],
    ctx_nb_ft["series"].anomaly,
    float(sc["tau_ft"]),
    "FT SE",
)
plt.show()
