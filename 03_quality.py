"""Decrypted quality at equal carrier size (the carrier has as many pixels as the photo),
after the sender's JPEG file (quality 95) and one platform recompression."""
import sys
from common import *
import bch25, greyseal as gs
from channel import platform, grey

CONDS = [("upload only", None, True), ("q=85", 85, True), ("q=75", 75, True), ("q=70", 70, True), ("q=60", 60, True)]
METHODS = ["BCH25 plain decoder", "BCH25", "Cryptagram-like (JPEG)", "GreySeal-T", "GreySeal-E WebP", "GreySeal-E AVIF", "GreySeal-E AVIF, L=16"]
key, mkey = os.urandom(32), os.urandom(32)
def experiment():
    global R, info
    R = {m: {c[0]: {"ok": 0, "acc": 0, "psnr": [], "ssim": []} for c in CONDS} for m in METHODS}
    info = {"avif_q": [], "webp_q": [], "jpeg_q": [], "avif16_q": [], "t_hw": []}
    for name in IMAGES:
        rgb = load(name); H, W, _ = rgb.shape
        car_b, side, _ = bch25.seal(rgb, key[:16], mkey)
        cars = {}
        for m, fmt, L, k in (("Cryptagram-like (JPEG)", "JPEG", 8, "jpeg_q"), ("GreySeal-E WebP", "WEBP", 8, "webp_q"),
                             ("GreySeal-E AVIF", "AVIF", 8, "avif_q"), ("GreySeal-E AVIF, L=16", "AVIF", 16, "avif16_q")):
            cars[m], inf = gs.seal_exact(rgb, key, (H, W), L, fmt); info[k].append(inf["quality"])
        car_t, tinf = gs.seal_tolerant(rgb, key, (H, W)); info["t_hw"].append(tinf["hw"])
        for cname, q, fancy in CONDS:
            for m, fc in (("BCH25 plain decoder", False), ("BCH25", True)):
                ok, p, sim = bch25.open_(platform(car_b, q, fancy=fc), side, key[:16], mkey)
                r = R[m][cname]; r["ok"] += 1; r["acc"] += ok; r["psnr"].append(psnr(p, rgb)); r["ssim"].append(ssim(p, rgb))
            for m, car in cars.items():
                out, inf = gs.open_exact(grey(platform(car, q)), key); r = R[m][cname]
                if out is not None:
                    r["ok"] += 1; r["acc"] += 1; r["psnr"].append(psnr(out, rgb)); r["ssim"].append(ssim(out, rgb))
            pl, bad, inf = gs.open_tolerant(grey(platform(car_t, q)), key); r = R["GreySeal-T"][cname]
            if pl is not None:
                out = gs.from_plane(pl, inf["hw"], (H, W)); r["ok"] += 1; r["acc"] += (len(bad) == 0)
                r["psnr"].append(psnr(out, rgb)); r["ssim"].append(ssim(out, rgb))
        print(name, {m: round(R[m]["q=85"]["psnr"][-1], 2) if R[m]["q=85"]["psnr"] else None for m in METHODS}, flush=True)
    json.dump({"R": R, "info": info}, open(os.path.join(HERE, "tables", "quality_raw.json"), "w"))

if "--table" in sys.argv:
    D = json.load(open(os.path.join(HERE, "tables", "quality_raw.json"))); R, info = D["R"], D["info"]
else:
    experiment()
# ideal half-size scheme: the photo reduced to half width and height without any noise, enlarged again
ideal = {"psnr": [], "ssim": []}
for name in IMAGES:
    rgb = load(name); H, W, _ = rgb.shape
    sm = Image.fromarray(rgb).resize((W // 2, H // 2), Image.LANCZOS).resize((W, H), Image.BICUBIC); sm = np.array(sm)
    ideal["psnr"].append(psnr(sm, rgb)); ideal["ssim"].append(ssim(sm, rgb)); ideal.setdefault("clamp", []).append(psnr(rgb.clip(70, 205), rgb))
n = len(IMAGES)
rows = []
for m in METHODS:
    cells = [m.replace("L=16", "$L=16$")]
    for cname, _, _ in CONDS:
        r = R[m][cname]
        cells.append(f"{np.mean(r['psnr']):.2f} / {np.mean(r['ssim']):.3f} ({r['acc']})" if r["psnr"] and r["ok"] == n else
                     (f"{np.mean(r['psnr']):.2f} / {np.mean(r['ssim']):.3f} ({r['acc']})" if r["psnr"] else f"-- (0)"))
    rows.append(cells)
rows.append("MID")
rows.append(["Ideal half size"] + [f"{np.mean(ideal['psnr']):.2f} / {np.mean(ideal['ssim']):.3f}"] * len(CONDS))
write_table("t_quality", "Quality of the decrypted photo at equal carrier size.", "tab:quality",
            ["Scheme"] + [c[0].replace("q=", "$q=") + ("$" if "q=" in c[0] else "") for c in CONDS], rows, align="lccccc",
            note=f"Mean PSNR (dB) / SSIM against the original photo over the {n} photos that decoded, and in brackets the number of photos accepted out of {n}. BCH25 accepts when the CLIP similarity is at least 0.74. GreySeal-T accepts when no region tag fails. GreySeal-E rejects or returns the exact sealed file. Ideal half size: an upper limit for any scheme that delivers half the width and height: the photo reduced to half size and enlarged again, without any channel noise.")
setnum(QualN=n, AvifQ=np.mean(info["avif_q"]), IdealHalf=np.mean(ideal["psnr"]), ClampOnly=np.mean(ideal["clamp"]))
for m, k in (("GreySeal-E AVIF", "E"), ("GreySeal-T", "T"), ("BCH25", "B"), ("BCH25 plain decoder", "Bp"), ("Cryptagram-like (JPEG)", "Cg"), ("GreySeal-E WebP", "Ew"), ("GreySeal-E AVIF, L=16", "Es")):
    for cname, tag in (("q=85", "EightyFive"), ("q=75", "SeventyFive"), ("q=60", "Sixty")):
        r = R[m][cname]
        if r["psnr"]: setnum(**{f"Q{k}{tag}": np.mean(r["psnr"]), f"Acc{k}{tag}": r["acc"]})
