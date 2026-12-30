"""Channel model: how much a platform's JPEG recompression changes grey cells and colour cells.
Random carriers, upload at quality 95, platform recompression at quality q (4:2:0)."""
import numpy as np
from common import *
from channel import platform, grey, decode
from greyseal import levels
import bch25

QS = [95, 90, 85, 80, 75, 70, 60, 50]
H, W = 768, 1152
rng = np.random.default_rng(7)
res = {"q": QS, "grey2": [], "grey2_max": [], "grey1": [], "rgb_fancy": [], "rgb_plain": [], "ser": {4: [], 8: [], 16: []}}
for q in QS:
    # analog grey cells 2x2 (circular error) and 1x1
    c = rng.integers(0, 256, (H // 2, W // 2)).astype(np.uint8)
    g = np.repeat(np.repeat(c, 2, 0), 2, 1)
    o = grey(platform(g, q)).astype(float).reshape(H // 2, 2, W // 2, 2).mean((1, 3))
    e = (o - c + 128) % 256 - 128; res["grey2"].append(float(e.std())); res["grey2_max"].append(float(np.abs(e).max()))
    c1 = rng.integers(0, 256, (H, W)).astype(np.uint8)
    e1 = (grey(platform(c1, q)).astype(float) - c1 + 128) % 256 - 128; res["grey1"].append(float(e1.std()))
    # colour cells as in BCH25: one value per 2x2 block in each of R, G, B; their decoder
    rgb = np.repeat(np.repeat(rng.integers(0, 256, (H // 2, W // 2, 3)).astype(np.uint8), 2, 0), 2, 1)
    for fancy, k in ((True, "rgb_fancy"), (False, "rgb_plain")):
        out = bch25.read_result(platform(rgb, q, fancy=fancy))[0::2, 0::2].astype(float)
        e = (out - rgb[0::2, 0::2] + 128) % 256 - 128; res[k].append(float(e.std()))
    # digital symbols
    for L in (4, 8, 16):
        s = rng.integers(0, L, (H // 2, W // 2)); lv = levels(L)
        g = np.repeat(np.repeat(lv[s], 2, 0), 2, 1).astype(np.uint8)
        m = grey(platform(g, q)).astype(float).reshape(H // 2, 2, W // 2, 2).mean((1, 3))
        res["ser"][L].append(float(np.mean(np.argmin(np.abs(m[..., None] - lv), -1) != s)))
    print(q, res["grey2"][-1], res["grey2_max"][-1], res["rgb_fancy"][-1], res["rgb_plain"][-1], [res["ser"][L][-1] for L in (4, 8, 16)], flush=True)
json.dump(res, open(os.path.join(HERE, "nums", "channel_raw.json").replace("nums", "tables"), "w"))
ncell = (H // 2) * (W // 2)
def ser(x): return "0" if x == 0 else f"{x:.1e}".replace("e-0", "e$-$").replace("e-", "e$-$")
rows = [[q, f"{res['rgb_plain'][i]:.1f}", f"{res['rgb_fancy'][i]:.1f}", f"{res['grey1'][i]:.1f}", f"{res['grey2'][i]:.2f}",
         f"{res['grey2_max'][i]:.1f}", ser(res['ser'][4][i]), ser(res['ser'][8][i]), ser(res['ser'][16][i])] for i, q in enumerate(QS)]
write_table("t_channel", "Change of carrier values after one platform recompression.", "tab:channel",
            ["$q$", "RGB, plain", "RGB, smoothed", "Grey $1\\times1$", "Grey $2\\times2$", "Max", "$L=4$", "$L=8$", "$L=16$"], rows,
            align="rrrrrrrrr", group="& \\multicolumn{5}{c}{Standard deviation of the change (grey levels)} & \\multicolumn{3}{c}{Symbol error rate} \\\\ \\cmidrule(lr){2-6}\\cmidrule(lr){7-9}",
            note=f"Random carriers of {H}$\\times${W} pixels saved at quality 95 and recompressed at quality $q$. RGB: one value per $2\\times2$ block in each colour as in \\cite{{boldyreva2026}}, read with their decoder; plain = platform decoder without colour smoothing, smoothed = libjpeg default. Grey: one value per pixel or per $2\\times2$ cell; Max = largest change of a $2\\times2$ cell. Symbol errors among {ncell:,} cells with $L$ grey levels.".replace(",", "{,}"))
i85 = QS.index(85); i75 = QS.index(75); i70 = QS.index(70)
setnum(ChRGBplainEightyFive=res["rgb_plain"][i85], ChRGBfancyEightyFive=res["rgb_fancy"][i85], ChGreyEightyFive=f"{res['grey2'][i85]:.2f}",
       ChGreyMaxSeventy=res["grey2_max"][i70], ChGreySeventyFive=f"{res['grey2'][i75]:.2f}", ChGreyOneEightyFive=res["grey1"][i85])
fig, ax = plt.subplots(1, 2, figsize=(W2, 2.5))
ax[0].plot(QS, res["rgb_fancy"], "o-", ms=4, c=C2, label="RGB cells, smoothing decoder")
ax[0].plot(QS, res["rgb_plain"], "s-", ms=4, c=C5, label="RGB cells, plain decoder")
ax[0].plot(QS, res["grey1"], "^-", ms=4, c=C4, label="grey, one value per pixel")
ax[0].plot(QS, res["grey2"], "d-", ms=4, c=C1, label="grey, one value per 2$\\times$2 cell")
ax[0].set_xlabel("Platform JPEG quality $q$"); ax[0].set_ylabel("Std. of change (grey levels)"); ax[0].invert_xaxis(); ax[0].legend(frameon=False, fontsize=7, loc="upper left"); ax[0].set_ylim(-2, 78)
for L, c, m in ((4, C3, "o"), (8, C1, "s"), (16, C2, "^")):
    ax[1].semilogy(QS, np.maximum(res["ser"][L], 1 / ncell / 2), m + "-", ms=4, c=c, label=f"$L={L}$ ({int(np.log2(L))} bits per cell)")
ax[1].axhline(1 / ncell, ls=":", c="0.5", lw=0.8); ax[1].text(94, 1.4 / ncell, "no error", fontsize=7, color="0.4")
ax[1].set_xlabel("Platform JPEG quality $q$"); ax[1].set_ylabel("Symbol error rate"); ax[1].invert_xaxis(); ax[1].legend(frameon=False, fontsize=7, loc="upper left"); ax[1].set_ylim(1e-6, 30)
for a, t in zip(ax, "ab"): a.set_title(f"({t})", loc="left")
savefig(fig, "fig_channel")
