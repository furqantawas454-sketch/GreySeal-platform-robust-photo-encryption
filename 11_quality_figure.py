"""Quality and acceptance against the platform quality (reads quality_raw.json and lowq_raw.json)."""
from common import *
Q = json.load(open(os.path.join(HERE, "tables", "quality_raw.json")))["R"]
L = json.load(open(os.path.join(HERE, "tables", "lowq_raw.json")))
n = len(IMAGES)
qa = [85, 75, 70, 60]; ql = [55, 50, 45, 40, 35, 30]
series = [("BCH25 (smoothing decoder)", Q["BCH25"], None, C2, "o-"), ("BCH25 (plain decoder)", Q["BCH25 plain decoder"], None, C5, "s-"),
          ("GreySeal-T, $D=6$", Q["GreySeal-T"], L["GreySeal-T, $D=6$"], C3, "^-"), ("GreySeal-T, $D=12$", None, L["GreySeal-T, $D=12$"], C3, "^:"),
          ("GreySeal-E, $L=8$", Q["GreySeal-E AVIF"], L["GreySeal-E, $L=8$"], C1, "d-"), ("GreySeal-E, $L=4$", None, L["GreySeal-E, $L=4$"], C1, "d:")]
fig, ax = plt.subplots(1, 2, figsize=(W2, 2.6))
for lab, a, b, c, st in series:
    xs, ps, acc = [], [], []
    if a:
        for q in qa:
            r = a[f"q={q}"]; xs.append(q); ps.append(np.mean(r["psnr"]) if r["psnr"] else np.nan); acc.append(100 * r["acc"] / n)
    if b:
        for q in ql:
            r = b[str(q)]; xs.append(q); ps.append(np.mean(r["psnr"]) if r["psnr"] else np.nan); acc.append(100 * r["acc"] / n)
    ax[0].plot(xs, ps, st, c=c, ms=3.5, label=lab); ax[1].plot(xs, acc, st, c=c, ms=3.5, label=lab)
ax[0].set_ylabel("PSNR of decoded photos (dB)"); ax[1].set_ylabel("Photos accepted (%)")
for a, t in zip(ax, "ab"):
    a.invert_xaxis(); a.set_xlabel("Platform JPEG quality $q$"); a.set_title(f"({t})", loc="left")
ax[1].set_ylim(-3, 105)
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.0))
fig.subplots_adjust(wspace=0.28, top=0.80)
savefig(fig, "fig_quality")
