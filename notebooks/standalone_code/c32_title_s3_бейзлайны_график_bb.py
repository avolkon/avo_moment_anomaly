# @title §3: график скора лучшего бейзлайна на тесте
scores = compute_baseline_scores(
    bb_method, ctx_198["values"], ctx_198["splits"]["fit"]
)
tau = threshold_from_val(scores[ctx_198["splits"]["val"]], "max")
plot_baseline_scores_test(
    ctx_198["values"],
    scores[ctx_198["splits"]["test"]],
    ctx_198["splits"]["test"],
    ctx_198["series"].anomaly,
    tau,
    bb_method,
)
plt.show()
