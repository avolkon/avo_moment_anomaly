# @title §4: панели реконструкции ZS
if torch.cuda.is_available():
    torch.cuda.empty_cache()
ctx_nb_zs = NB_RUN.ctx
a0, _ = ctx_nb_zs["series"].anomaly
starts = [a0 - 1024, a0 - 256, a0, a0 + 256]
plot_reconstruction_windows(
    NB_RUN.model_zs,
    ctx_nb_zs["values"],
    ctx_nb_zs["labels"],
    ctx_nb_zs["splits"]["test"],
    DEVICE,
    starts,
)
plt.show()
