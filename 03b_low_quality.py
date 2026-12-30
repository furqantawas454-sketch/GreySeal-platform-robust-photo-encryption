"""Where do the two GreySeal modes stop working? Platform qualities below 60 (no CLIP, so fast)."""
from common import *
import greyseal as gs
from channel import platform, grey
key = os.urandom(32); QS = [55, 50, 45, 40, 35, 30]
CASES = [("GreySeal-E, $L=8$", "E", 8, None), ("GreySeal-E, $L=4$", "E", 4, None), ("GreySeal-T, $D=6$", "T", None, 6.0), ("GreySeal-T, $D=8$", "T", None, 8.0), ("GreySeal-T, $D=12$", "T", None, 12.0)]
R = {c[0]: {q: {"acc": 0, "psnr": [], "marked": []} for q in QS} for c in CASES}
for name in IMAGES:
    rgb = load(name); H, W, _ = rgb.shape
    for lab, mode, L, D in CASES:
        if mode == "E": car, _ = gs.seal_exact(rgb, key, (H, W), L)
        else: car, info = gs.seal_tolerant(rgb, key, (H, W), D=D); nreg = None
        for q in QS:
            r = R[lab][q]; img = grey(platform(car, q))
            if mode == "E":
                out, _ = gs.open_exact(img, key)
                if out is not None: r["acc"] += 1; r["psnr"].append(psnr(out, rgb))
            else:
                pl, bad, inf = gs.open_tolerant(img, key)
                if pl is None: continue
                out = gs.from_plane(pl, inf["hw"], (H, W)); r["psnr"].append(psnr(out, rgb)); r["acc"] += (len(bad) == 0)
                h, w = inf["hw"]; s = gs.B * gs.R; ntot = ((3 * h // 2 + s - 1) // s) * ((w + s - 1) // s); r["marked"].append(100 * len(bad) / ntot)
    print(name, flush=True)
json.dump({lab: {str(q): v for q, v in d.items()} for lab, d in R.items()}, open(os.path.join(HERE, "tables", "lowq_raw.json"), "w"))
n = len(IMAGES); rows = []
for lab, mode, _, _ in CASES:
    cells = [lab]
    for q in QS:
        r = R[lab][q]
        if mode == "E": cells.append(f"{np.mean(r['psnr']):.1f} ({r['acc']})" if r["psnr"] else "-- (0)")
        else: cells.append(f"{np.mean(r['psnr']):.1f} ({r['acc']}, {np.mean(r['marked']):.0f}\\%)" if r["psnr"] else "--")
    rows.append(cells)
write_table("t_lowq", "Behaviour of the two modes on harsh platforms.", "tab:lowq", ["Mode"] + [f"$q={q}$" for q in QS], rows, align="l" + "c" * len(QS),
            note=f"Mean PSNR (dB) of the decrypted photo at full size over the photos that decoded. Exact mode: in brackets the number of photos out of {n} that were returned exactly (all others were rejected). Tolerant mode: number of photos with no region marked, and the mean share of regions marked by honest noise.")
for lab, k in (("GreySeal-E, $L=8$", "EEight"), ("GreySeal-E, $L=4$", "EFour")):
    ok = [q for q in QS if R[lab][q]["acc"] == n]; setnum(**{f"Low{k}All": min(ok) if ok else 0})
