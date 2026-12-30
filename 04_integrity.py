"""Forged edits against GreySeal. Exact mode: every outcome must be 'rejected' or 'exact original'.
Tolerant mode: detection rate, tamper map, and honest acceptance for several step sizes D."""
from common import *
import greyseal as gs
from channel import platform, grey
from scipy.stats import norm
from PIL import ImageDraw, ImageFont

key = os.urandom(32)
def mask(shape, s, size, xy):
    m = Image.new("L", (shape[1], shape[0]), 0)
    ImageDraw.Draw(m).text(xy, s, fill=255, font=ImageFont.truetype("DejaVuSans-Bold.ttf", size)); return np.array(m) > 0

# ---------------------------------------------------------------- exact mode
E = {k: {"rejected": 0, "original": 0, "other": 0} for k in ("cover", "text", "splice", "cells1", "cells50", "cells500", "header")}
for n, name in enumerate(IMAGES):
    rgb = load(name); H, W, _ = rgb.shape
    car, _ = gs.seal_exact(rgb, key, (H, W)); car2, _ = gs.seal_exact(load(IMAGES[(n + 3) % len(IMAGES)]), key, (H, W))
    ref, _ = gs.open_exact(grey(platform(car, 85)), key)
    r = np.random.default_rng(n); edits = {}
    c = car.astype(int); c[H // 4:3 * H // 4, W // 4:3 * W // 4] -= 65; edits["cover"] = c
    c = car.astype(int); c[mask((H, W), "FAKE", H // 5, (W // 8, H // 3))] -= 65; edits["text"] = c
    c = car.copy(); c[H // 3:H // 3 + int(.3 * H), W // 3:W // 3 + int(.3 * W)] = car2[H // 3:H // 3 + int(.3 * H), W // 3:W // 3 + int(.3 * W)]; edits["splice"] = c
    for k, m in (("cells1", 1), ("cells50", 50), ("cells500", 500)):
        c = car.astype(int); cells = r.choice((H // 2) * (W // 2), m, replace=False)
        for cc in cells:
            y, x = divmod(cc, W // 2); y = max(y, 8)            # body cells (header is in the first rows)
            c[2 * y:2 * y + 2, 2 * x:2 * x + 2] = (c[2 * y, 2 * x] + 100) % 256
        edits[k] = c
    c = car.astype(int); c[0:2, 0:40] = 255 - c[0:2, 0:40]; edits["header"] = c
    for k, c in edits.items():
        out, inf = gs.open_exact(grey(platform(np.clip(c, 0, 255).astype(np.uint8), 85)), key)
        E[k]["rejected" if out is None else ("original" if np.array_equal(out, ref) else "other")] += 1
print(E, flush=True)

# ---------------------------------------------------------------- tolerant mode
def plane_delta_to_carrier(car, info, dplane):
    Wc = car.shape[1] // 2 * 2; flat = np.zeros(((car.shape[0] - info["band_rows"]) // 2) * (Wc // 2))
    flat[: dplane.size] = dplane.ravel()
    d = np.repeat(np.repeat(flat.reshape(-1, Wc // 2), 2, 0), 2, 1)
    out = car.astype(float); out[info["band_rows"]: info["band_rows"] + d.shape[0], :Wc] += d
    return (out % 256).astype(np.uint8)

T = {}; HON = {}
for D in (4.0, 6.0, 8.0, 10.0):
    det = {}; hon = {q: 0 for q in (85, 75, 70, 60)}; cover = []
    for n, name in enumerate(IMAGES):
        rgb = load(name); H, W, _ = rgb.shape
        car, info = gs.seal_tolerant(rgb, key, (H, W), D=D); h, w = info["hw"]; pl = info["plane"]
        for q in hon:
            _, bad, _ = gs.open_tolerant(grey(platform(car, q)), key); hon[q] += (len(bad) == 0)
        sh = pl.shape; ed = {}
        d = np.zeros(sh); d[h // 4:3 * h // 4, w // 4:3 * w // 4] = -60; ed["cover"] = d
        d = np.zeros(sh); d[mask(sh, "FAKE", h // 4, (w // 8, h // 3))] = -60; ed["text"] = d
        d = np.zeros(sh); d[mask(sh, "7", max(12, h // 25), (w // 2, h // 2))] = -60; ed["digit"] = d
        cb = np.where(np.add.outer(np.arange(sh[0]), np.arange(sh[1])) % 2 == 0, 40, -40)
        mm = mask(sh, "FAKE", h // 4, (w // 8, h // 3)); d = np.zeros(sh); d[mm] = cb[mm]; ed["zero-mean text"] = d
        other = gs.to_plane(load(IMAGES[(n + 7) % len(IMAGES)]), (h, w))
        y0, x0, hh, ww = h // 3, w // 3, int(.3 * h), int(.3 * w)
        d = np.zeros(sh); d[y0:y0 + hh, x0:x0 + ww] = other[y0:y0 + hh, x0:x0 + ww].astype(float) - pl[y0:y0 + hh, x0:x0 + ww]; ed["paste"] = d
        d = np.zeros(sh); d[h // 2:h // 2 + 4, w // 3:w // 3 + 4] = -20; ed["blemish"] = d
        d = np.zeros(sh); d[h:, :w // 2] = 30; ed["colour"] = d                       # shift the Cb plane
        for k, d in ed.items():
            _, bad, _ = gs.open_tolerant(grey(platform(plane_delta_to_carrier(car, info, d), 85)), key)
            det.setdefault(k, 0); det[k] += (len(bad) > 0)
            if k in ("cover", "paste", "digit", "text"):
                ys, xs = np.nonzero(d); edited = {(a // (gs.B * gs.R), b // (gs.B * gs.R)) for a, b in zip(ys, xs)}
                cover.append(len(edited & bad) / len(edited))
    T[D] = det; HON[D] = hon; HON[D]["map"] = float(np.mean(cover))
    print(D, det, hon, flush=True)

# ---------------------------------------------------------------- one block: pass rate against the size of the edit
rng = np.random.default_rng(5); sig = 2.5 / 1.0        # honest noise per sample at q=75 (Table channel)
D = 6.0; rms_list = [0.5, 1, 2, 3, 4, 6, 8, 12, 16]; meas = {"spread": [], "sparse": []}; theo = []
blocks = [gs.to_plane(load(nm), (288, 192))[:288].astype(float) for nm in IMAGES[:6]]
for rms in rms_list:
    for kind in ("spread", "sparse"):
        acc = 0; N = 3000
        for t in range(N):
            P = gs.patterns(rng.bytes(32), rng.bytes(12))
            b = blocks[t % 6]; y, x = 8 * rng.integers(0, 36), 8 * rng.integers(0, 24); x0 = b[y:y + 8, x:x + 8]
            if kind == "spread": e = rng.normal(0, rms, (8, 8)); e -= e.mean()
            else:
                e = np.zeros((8, 8)); idx = rng.choice(64, 4, replace=False); e.flat[idx] = np.array([1, -1, 1, -1]) * rms * 4
            v0 = np.einsum("ab,kab->k", x0, P); hb, i0 = gs.round_select(v0, D)
            v1 = np.einsum("ab,kab->k", x0 + e + rng.normal(0, sig, (8, 8)), P)
            acc += np.array_equal(gs.round_again(v1, hb, D), i0)
        meas[kind].append(acc / N)
    s = rms / 8                                          # std of one keyed projection for a zero-mean edit
    a = np.linspace(D / 4, 3 * D / 4, 201)
    p1 = np.mean(norm.cdf((D - a) / np.hypot(s, sig / 8)) - norm.cdf(-a / np.hypot(s, sig / 8)))
    theo.append(p1 ** (gs.K - 1))
    print(rms, meas["spread"][-1], meas["sparse"][-1], theo[-1], flush=True)
json.dump({"E": E, "T": {str(k): v for k, v in T.items()}, "HON": {str(k): v for k, v in HON.items()},
           "sweep": {"rms": rms_list, "meas": meas, "theo": theo}}, open(os.path.join(HERE, "tables", "integrity_raw.json"), "w"), indent=1)
