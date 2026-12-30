"""Time of each scheme on one core (CPU), photo of 768x512 and an enlarged one of 1536x1024."""
import time, io
from common import *
import greyseal as gs, bch25
from channel import platform, grey
os.environ.setdefault("OMP_NUM_THREADS", "1")
import torch; torch.set_num_threads(1)
key, mkey = os.urandom(32), os.urandom(32)
def tm(f, n=3):
    t = []; 
    for _ in range(n):
        t0 = time.perf_counter(); r = f(); t.append(time.perf_counter() - t0)
    return min(t), r
rows = []
for nm, scale in (("Kodim23", 1), ("Kodim23", 2)):
    rgb = load(nm)
    if scale > 1: rgb = np.array(Image.fromarray(rgb).resize((rgb.shape[1] * scale, rgb.shape[0] * scale), Image.LANCZOS))
    H, W, _ = rgb.shape
    bch25.clip_feature(rgb)
    tb, (cb, side, _) = tm(lambda: bch25.seal(rgb, key[:16], mkey)); d = platform(cb, 85, fancy=False)
    tbo, _ = tm(lambda: bch25.open_(d, side, key[:16], mkey))
    tf, _ = tm(lambda: bch25.clip_feature(rgb))
    te, (ce, _) = tm(lambda: gs.seal_exact(rgb, key, (H, W)), 1); ge = grey(platform(ce, 85))
    teo, _ = tm(lambda: gs.open_exact(ge, key))
    tt, (ct, _) = tm(lambda: gs.seal_tolerant(rgb, key, (H, W))); gt = grey(platform(ct, 85))
    tto, _ = tm(lambda: gs.open_tolerant(gt, key))
    q, data = gs.fit_codec(rgb, 30000)
    ta, _ = tm(lambda: Image.fromarray(rgb).save(io.BytesIO(), "AVIF", quality=q), 1)
    rows.append([f"{W}$\\times${H}", f"{tb:.2f}", f"{tbo:.2f}", f"{tf:.2f}", f"{te:.2f}", f"{ta:.2f}", f"{teo:.2f}", f"{tt:.2f}", f"{tto:.2f}"])
    print(rows[-1], flush=True)
write_table("t_speed", "Time in seconds on one CPU core.", "tab:speed",
            ["Photo", "Seal", "Open", "CLIP", "Seal", "AVIF once", "Open", "Seal", "Open"], rows, align="lrrrrrrrr",
            group="& \\multicolumn{3}{c}{BCH25} & \\multicolumn{3}{c}{GreySeal-E} & \\multicolumn{2}{c}{GreySeal-T} \\\\ \\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-9}",
            note="Best of three runs (GreySeal-E seal: one run). BCH25 times include its CLIP feature (column CLIP). GreySeal-E sealing searches the AVIF quality that fills the carrier, which needs about seven AVIF encodings; AVIF once is one encoding. BCH25 first reduces photos to at most 1000 pixels on the longer side. Python code, not optimised.")
