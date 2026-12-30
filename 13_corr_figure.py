"""Pairs of neighbouring values of Kodim23 (brightness) and of its tolerant-mode carrier cells (fig_corr)."""
from common import *
ex = np.load(os.path.join(HERE, "tables", "sec_examples.npz"))
y = np.array(Image.fromarray(ex["rgb"]).convert("L")).astype(int); a = ex["a"].astype(int)
rng = np.random.default_rng(3); N = 2500
fig, axs = plt.subplots(2, 3, figsize=(W2, 4.3))
for r, (img, lab) in enumerate(((y, "photo"), (a, "GreySeal-T cells"))):
    H, W = img.shape; i = rng.integers(0, H - 1, N); j = rng.integers(0, W - 1, N)
    for c, (di, dj, t) in enumerate(((0, 1, "horizontal"), (1, 0, "vertical"), (1, 1, "diagonal"))):
        x0, x1 = img[i, j], img[i + di, j + dj]; ax = axs[r, c]
        ax.plot(x0, x1, ".", ms=1.2, c=C1 if r == 0 else C4, alpha=.6)
        ax.set_xlim(0, 255); ax.set_ylim(0, 255); ax.set_aspect("equal"); ax.set_xticks([0, 128, 255]); ax.set_yticks([0, 128, 255])
        ax.set_title(f"{lab}, {t}, r = {np.corrcoef(x0, x1)[0, 1]:.4f}", fontsize=7); ax.tick_params(labelsize=7)
        if c == 0: ax.set_ylabel("neighbour value", fontsize=8)
        if r == 1: ax.set_xlabel("value", fontsize=8)
fig.subplots_adjust(wspace=0.3, hspace=0.3)
savefig(fig, "fig_corr")
