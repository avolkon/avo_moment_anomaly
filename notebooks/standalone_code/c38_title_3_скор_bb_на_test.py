# @title §3: скор BB на test
ctx = NB_RUN.ctx
bb = NB_RUN.bb
scores = compute_baseline_scores(bb, ctx["values"], ctx["splits"]["fit"])
tau = threshold_from_val(scores[ctx["splits"]["val"]], "max")
plot_baseline_scores_test(
    ctx['values'], scores[ctx['splits']['test']],
    ctx['splits']['test'], ctx['series'].anomaly, tau, bb,
)
plt.show()
