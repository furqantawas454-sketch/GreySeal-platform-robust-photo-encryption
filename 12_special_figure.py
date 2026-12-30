"""Figure of the special images (black, white, checkerboard), their carriers in both modes,
and the histogram of the tolerant-mode cells."""
from common import *
import greyseal as gs
key = os.urandom(32)
imgs = (("black", np.zeros((512, 512, 3), np.uint8)), ("white", np.full((512, 512, 3), 255, np.uint8)),
        ("checkerboard", ((np.indices((512, 512)) // 32).sum(0) % 2 * 255).astype(np.uint8)[..., None].repeat(3, 2)))
fig, axs = plt.subplots(3, 5, figsize=(W2, 4.6), gridspec_kw={"width_ratios": [1, 1, 1, 1.25, 1.25]})
for r, (nm, img) in enumerate(imgs):
    e, _ = gs.seal_exact(img, key, (512, 512)); t, ti = gs.seal_tolerant(img, key, (512, 512))
    h, w = ti["hw"]
    s = np.argmin(np.abs(gs.cell_means(e).ravel()[gs.HDR_CELLS:][:, None] - gs.levels(8)[None]), 1)
    a = gs.cell_means(t[ti["band_rows"]:]).ravel()[: (3 * h // 2) * w].round().astype(int)
    for c, (im, tt) in enumerate(((img, nm), (e, "GreySeal-E carrier"), (t, "GreySeal-T carrier"))):
        axs[r, c].imshow(im, cmap="gray", vmin=0, vmax=255); axs[r, c].set_xticks([]); axs[r, c].set_yticks([])
        if r == 0 or c == 0: axs[r, c].set_title(tt, fontsize=7)
    axs[r, 3].bar(np.arange(8), np.bincount(s, minlength=8), color=C3, width=.7); axs[r, 3].set_xticks(range(8))
    axs[r, 4].hist(a, 256, range=(0, 256), color=C4, histtype="stepfilled")
    for c in (3, 4): axs[r, c].tick_params(labelsize=6)
    if r == 0: axs[r, 3].set_title("E symbols", fontsize=7); axs[r, 4].set_title("T cell values", fontsize=7)
fig.subplots_adjust(wspace=0.35, hspace=0.25, left=0.02, right=0.99, top=0.95, bottom=0.05)
savefig(fig, "fig_special")
