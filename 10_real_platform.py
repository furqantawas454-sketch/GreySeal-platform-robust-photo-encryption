"""Test GreySeal on a real photo platform.
Step 1:  python 10_real_platform.py make  out_folder      -> writes carriers (PNG) and the key file
Step 2:  upload the PNG files to the platform (for example in a private album), then download them again
Step 3:  python 10_real_platform.py check out_folder downloaded_folder
         -> for every downloaded file: was it opened exactly (exact mode), how many regions were marked
            (tolerant mode), the measured noise of the cells and the size the platform returned.
The downloaded files must keep the names of the uploaded ones (for example GS_E_Kodim01.png -> GS_E_Kodim01.jpg)."""
import sys, os, glob, json
import numpy as np
from PIL import Image
from common import load, psnr, KODAK
import greyseal as gs

def make(out, names=KODAK[:10]):
    os.makedirs(out, exist_ok=True); key = os.urandom(32); open(os.path.join(out, "key.bin"), "wb").write(key)
    rng = np.random.default_rng(1); probe = rng.integers(0, 256, (384, 576)).astype(np.uint8)
    np.save(os.path.join(out, "probe.npy"), probe)
    Image.fromarray(np.repeat(np.repeat(probe, 2, 0), 2, 1)).save(os.path.join(out, "GS_probe.png"))
    for nm in names:
        rgb = load(nm); H, W, _ = rgb.shape
        Image.fromarray(gs.seal_exact(rgb, key, (H, W))[0]).save(os.path.join(out, f"GS_E_{nm}.png"))
        Image.fromarray(gs.seal_tolerant(rgb, key, (H, W))[0]).save(os.path.join(out, f"GS_T_{nm}.png"))
    print("wrote", 2 * len(names) + 1, "carriers to", out)

def check(out, down):
    key = open(os.path.join(out, "key.bin"), "rb").read(); res = []
    for f in sorted(glob.glob(os.path.join(down, "GS_*"))):
        base = os.path.splitext(os.path.basename(f))[0]; img = np.array(Image.open(f).convert("L")); r = {"file": base, "size": img.shape}
        if base == "GS_probe":
            p = np.load(os.path.join(out, "probe.npy"))
            if img.shape == (2 * p.shape[0], 2 * p.shape[1]):
                e = (gs.cell_means(img) - p + 128) % 256 - 128; r.update(cell_std=float(e.std()), cell_max=float(np.abs(e).max()))
            else: r["note"] = "platform changed the size"
        elif base.startswith("GS_E_"):
            rgb = load(base[5:]); o, inf = gs.open_exact(img, key)
            r.update(opened=o is not None, why=inf["why"], rs_fixed=inf.get("rs_fixed"), psnr=None if o is None else psnr(o, rgb))
        elif base.startswith("GS_T_"):
            rgb = load(base[5:]); pl, bad, inf = gs.open_tolerant(img, key)
            r.update(opened=pl is not None, marked_regions=None if bad is None else len(bad),
                     psnr=None if pl is None else psnr(gs.from_plane(pl, inf["hw"], rgb.shape[:2]), rgb))
        res.append(r); print(r)
    json.dump(res, open(os.path.join(down, "real_platform_results.json"), "w"), indent=1, default=str)

if __name__ == "__main__":
    make(sys.argv[2]) if sys.argv[1] == "make" else check(sys.argv[2], sys.argv[3])
