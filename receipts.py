"""Synthetic shop receipts with a total amount, for small but meaningful forged edits."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
FONT = "DejaVuSansMono.ttf"; FONTB = "DejaVuSansMono-Bold.ttf"
ITEMS = ["Bread", "Milk 1L", "Eggs x12", "Rice 5kg", "Tea 200g", "Sugar 1kg", "Oil 1L", "Soap", "Apples", "Lentils", "Butter", "Salt"]

def receipt(seed, total=None):
    r = np.random.default_rng(seed)
    W, H = 512, 704
    im = Image.new("RGB", (W, H), (246, 244, 238)); d = ImageDraw.Draw(im)
    f = ImageFont.truetype(FONT, 22); fb = ImageFont.truetype(FONTB, 30)
    d.text((W // 2 - 110, 30), "CITY MARKET", font=fb, fill=(20, 20, 20))
    d.text((40, 80), f"Receipt no. {r.integers(10000, 99999)}", font=f, fill=(40, 40, 40))
    y = 130; s = 0
    for it in r.choice(ITEMS, 8, replace=False):
        p = int(r.integers(50, 900)); s += p
        d.text((40, y), f"{it:<14}{p:>8}.00", font=f, fill=(30, 30, 30)); y += 38
    total = s if total is None else total
    d.line((40, y + 10, W - 40, y + 10), fill=(60, 60, 60), width=2)
    box = (40, y + 30, W - 40, y + 75)
    d.text((40, y + 34), f"TOTAL Rs {total:>8}.00", font=fb, fill=(10, 10, 10))
    d.text((40, H - 60), "Thank you", font=f, fill=(60, 60, 60))
    return np.array(im), s, box

def forged(seed):
    """Same receipt with a different total (first digit changed)."""
    a, s, box = receipt(seed)
    t = str(s); new = int(("9" if t[0] != "9" else "1") + t[1:]) if len(t) > 1 else s + 7
    b, _, _ = receipt(seed, new)
    return a, b, box
