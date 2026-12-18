# @title §3: скор BB на test
ctx_nb_198 = NB_RUN.ctx
bb = NB_RUN.bb
scores = compute_baseline_scores(
    bb, ctx_nb_198["values"], ctx_nb_198["splits"]["fit"]
)
tau = threshold_from_val(scores[ctx_nb_198["splits"]["val"]], "max")
plot_baseline_scores_test(
    ctx_nb_198["values"],
    scores[ctx_nb_198["splits"]["test"]],
    ctx_nb_198["splits"]["test"],
    ctx_nb_198["series"].anomaly,
    tau,
    bb,
)
plt.show()
