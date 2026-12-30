"""Forged photos against the rebuilt scheme of Boldyreva et al. (BCH25).
The attacker only edits the uploaded ciphertext (blind), except F4 and F5, where the attacker knows the
original pixels of the edited area (known plaintext). Accept = CLIP similarity >= tau (0.74 in their paper)."""
import sys
from common import *
import bch25, receipts
from channel import platform
from PIL import ImageDraw, ImageFont

key, mkey = os.urandom(16), os.urandom(32)
names = IMAGES + coco_files(200)
font = ImageFont.truetype("DejaVuSans-Bold.ttf", 10)

def text_mask(H, W, s="FAKE"):
    m = Image.new("L", (W, H), 0); d = ImageDraw.Draw(m)
    f = ImageFont.truetype("DejaVuSans-Bold.ttf", H // 4)
    d.text((W // 8, H // 3), s, fill=255, font=f); return np.array(m) > 0

def run(car, side, delta=None, fancy=False):
    c = car if delta is None else ((car.astype(np.int16) + delta) % 256).astype(np.uint8)
    return bch25.open_(platform(c, 85, fancy=fancy), side, key, mkey)

out = []; ex = {}
for n, name in enumerate(names):
    rgb = load(name); car, side, pt = bch25.seal(rgb, key, mkey); H, W, _ = pt.shape
    row = {"img": os.path.basename(name)}
    _, p0, row["honest_plain"] = run(car, side)
    row["honest_fancy"] = run(car, side, fancy=True)[2]
    row["honest_none"] = float(side[1] @ bch25.clip_feature(bch25.decrypt(platform(car, None), key, side[0])))
    d = np.zeros(pt.shape, np.int16); d[H // 4:3 * H // 4, W // 4:3 * W // 4] = -65
    _, p1, row["F1_cover"] = run(car, side, d)
    d = np.zeros(pt.shape, np.int16); d[text_mask(H, W)] = -65
    _, p2, row["F2_text"] = run(car, side, d)
    d = np.zeros(pt.shape, np.int16); d[: H // 2] = 45
    _, p3, row["F3_light"] = run(car, side, d)
    other = bch25.pre_process(np.array(Image.fromarray(load(names[(n + 7) % len(names)])).resize((W, H))))
    y0, x0, hh, ww = H // 3, W // 3, int(.3 * H), int(.3 * W)
    d = np.zeros(pt.shape, np.int16)
    d[y0:y0 + hh, x0:x0 + ww] = other[y0:y0 + hh, x0:x0 + ww].astype(np.int16) - pt[y0:y0 + hh, x0:x0 + ww]
    _, p4, row["F4_paste"] = run(car, side, d)
    out.append(row); print(n, row, flush=True)
    if name == "Kodim23": ex.update(orig=pt, honest=p0, cover=p1, text=p2, paste=p4)
rec = []
for s in range(50):
    a, b, box = receipts.forged(s)
    car, side, pt = bch25.seal(a, key, mkey); fb = bch25.pre_process(b)
    d = fb.astype(np.int16) - pt                         # attacker knows the receipt layout and old total
    _, ph, sh = run(car, side); _, pf, sf = run(car, side, d)
    rec.append({"honest": sh, "forged": sf})
    if s == 0: ex.update(rec_orig=pt, rec_forged=pf)
json.dump({"photos": out, "receipts": rec}, open(os.path.join(HERE, "tables", "attack_raw.json"), "w"), indent=1)
np.savez_compressed(os.path.join(HERE, "tables", "attack_examples.npz"), **ex)
