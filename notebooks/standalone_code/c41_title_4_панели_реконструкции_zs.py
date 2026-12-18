# @title §4: панели реконструкции ZS
if torch.cuda.is_available():
    torch.cuda.empty_cache()
ctx = NB_RUN.ctx
a0, _ = ctx["series"].anomaly
starts = [a0 - 1024, a0 - 256, a0, a0 + 256]
plot_reconstruction_windows(
    NB_RUN.model_zs, ctx['values'], ctx['labels'],
    ctx['splits']['test'], DEVICE, starts,
)
plt.show()
