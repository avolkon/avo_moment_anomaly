# @title §5: скор FT на test
ctx = NB_RUN.ctx
sc = NOTEBOOK_ARTIFACTS['moment_test_scores_198']
plot_moment_scores_test(
    ctx['values'], sc['ft_se'], ctx['splits']['test'],
    ctx['labels'], ctx['series'].anomaly, float(sc['tau_ft']),
    'FT SE',
)
plt.show()
