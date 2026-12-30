"""Example figures: carriers and decrypted photos (fig_carriers), tamper map of the tolerant mode (fig_tamper),
and histograms of the carriers (fig_hist)."""
from common import *
import bch25, greyseal as gs
from channel import platform, grey
from PIL import ImageDraw, ImageFont
key, mkey = os.urandom(32), os.urandom(32)
name = "Kodim23"; rgb = load(name); H, W, _ = rgb.shape
cb, side, _ = bch25.seal(rgb, key[:16], mkey)
ce, _ = gs.seal_exact(rgb, key, (H, W)); ct, ti = gs.seal_tolerant(rgb, key, (H, W))
_, pf, sf = bch25.open_(platform(cb, 85, fancy=True), side, key[:16], mkey)
_, pp, sp = bch25.open_(platform(cb, 85, fancy=False), side, key[:16], mkey)
oe, _ = gs.open_exact(grey(platform(ce, 85)), key)
pl, bad, inf = gs.open_tolerant(grey(platform(ct, 85)), key); ot = gs.from_plane(pl, inf["hw"], (H, W))
fig, axs = plt.subplots(2, 4, figsize=(W2, 2.75))
top = [(rgb, "original photo"), (cb, "BCH25 carrier"), (ce, "GreySeal-E carrier"), (ct, "GreySeal-T carrier")]
bot = [(pf, f"BCH25, smoothing dec., {psnr(pf, rgb):.1f} dB"), (pp, f"BCH25, plain dec., {psnr(pp, rgb):.1f} dB"),
       (oe, f"GreySeal-E, {psnr(oe, rgb):.1f} dB"), (ot, f"GreySeal-T, {psnr(ot, rgb):.1f} dB")]
for a, (im, t) in zip(axs.ravel(), top + bot):
    a.imshow(im, cmap="gray", vmin=0, vmax=255); a.set_xticks([]); a.set_yticks([]); a.set_title(t, fontsize=7)
fig.subplots_adjust(wspace=0.04, hspace=0.16, top=0.94, bottom=0.01, left=0.01, right=0.99)
savefig(fig, "fig_carriers")

# tamper map: edit the plane of a second photo (text + digit), platform q = 85
nm2 = "Kodim15"; rgb2 = load(nm2); H2, W2_, _ = rgb2.shape
car, info = gs.seal_tolerant(rgb2, key, (H2, W2_)); h, w = info["hw"]; pl0 = info["plane"]
m = Image.new("L", (w, pl0.shape[0]), 0); dr = ImageDraw.Draw(m)
dr.text((w // 10, h // 8), "FAKE", fill=255, font=ImageFont.truetype("DejaVuSans-Bold.ttf", h // 6))
dr.text((int(w * .7), int(h * .65)), "7", fill=128, font=ImageFont.truetype("DejaVuSans-Bold.ttf", h // 10))
mk = np.array(m); d = np.where(mk == 255, 40.0 - pl0, np.where(mk == 128, 225.0 - pl0, 0.0))   # known plaintext: word dark, digit bright
Wc = car.shape[1] // 2 * 2; flat = np.zeros(((car.shape[0] - info["band_rows"]) // 2) * (Wc // 2)); flat[: d.size] = d.ravel()
dd = np.repeat(np.repeat(flat.reshape(-1, Wc // 2), 2, 0), 2, 1); c2 = car.astype(float)
c2[info["band_rows"]: info["band_rows"] + dd.shape[0], :Wc] += dd; c2 = (c2 % 256).astype(np.uint8)
plf, badf, inf = gs.open_tolerant(grey(platform(c2, 85)), key); outf = gs.from_plane(plf, (h, w))
fig, axs = plt.subplots(1, 3, figsize=(W2, 1.9))
axs[0].imshow(gs.from_plane(pl0, (h, w))); axs[0].set_title("sealed photo (plane size)", fontsize=7)
axs[1].imshow(outf); axs[1].set_title("received after the edit, $q=85$", fontsize=7)
axs[2].imshow(outf)
s = gs.B * gs.R
for (i, j) in badf:
    if i * s < h: axs[2].add_patch(plt.Rectangle((j * s - .5, i * s - .5), s, s, fill=True, fc=C2, alpha=.45, ec=C2, lw=.6))
axs[2].set_title(f"{sum(1 for i, j in badf if i * s < h)} brightness regions marked", fontsize=7)
for a in axs: a.set_xticks([]); a.set_yticks([])
fig.subplots_adjust(wspace=0.04)
savefig(fig, "fig_tamper")
setnum(TamperRegions=len(badf))

# histograms
ex = np.load(os.path.join(HERE, "tables", "sec_examples.npz"))
fig, axs = plt.subplots(1, 3, figsize=(W2, 1.9))
y = np.array(Image.fromarray(ex["rgb"]).convert("L"))
axs[0].hist(y.ravel(), 256, (0, 256), color=C1, histtype="stepfilled"); axs[0].set_title("photo (brightness)", fontsize=8)
axs[1].bar(np.arange(8), np.bincount(ex["s"], minlength=8), color=C3, width=.7); axs[1].set_title("GreySeal-E symbols", fontsize=8); axs[1].set_xticks(range(8))
axs[2].hist(ex["a"].ravel(), 256, (0, 256), color=C4, histtype="stepfilled"); axs[2].set_title("GreySeal-T cells", fontsize=8)
for a in axs: a.set_xlabel("value"); a.tick_params(labelsize=7)
axs[0].set_ylabel("count")
fig.subplots_adjust(wspace=0.3)
savefig(fig, "fig_hist")
