"""Rebuild of the compression-tolerant scheme of Boldyreva, Cheng and Hussein (Asiacrypt 2025,
ePrint 2026/585), following their released code (github.com/BerryYoghurt/IE-extension-AsiaCrypt,
commit 3bad91c, Python decoder path). Image part only: the nonce and the encrypted CLIP feature
with its HMAC are sent in a separate lossless strip, which is modelled here as error-free.
  Enc: clamp to [70,205], add AES-CTR keystream mod 256, keep one value per 2x2 block (all colours).
  Dec: decode without chroma upsampling, subtract keystream, median-filter outliers, keep 2x2 blocks.
  Check: HMAC on the sent feature f; accept if cos(f, CLIP(decrypted)) >= tau (tau = 0.74 in the paper).
  The released code computes the similarity but does not use it (line `ret = ret and sim > 0.9` is
  commented out), so it accepts whenever the HMAC on f is valid."""
import io, os, math, hmac, hashlib
import numpy as np, scipy.signal
from PIL import Image
from jpeglib import read_dct, from_dct, read_spatial
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from channel import TMP

RL, RR = 70, 205
TAU = 0.74

def pre_process(rgb):
    im = Image.fromarray(rgb); w, h = im.size
    if w > 1000 or h > 1000:
        r = max(w, h) / 1000.0; w /= r; h /= r
    w16, h16 = math.ceil(w / 16) * 16, math.ceil(h / 16) * 16
    a = np.array(im.resize((w16, h16))).copy()
    a[a <= RL] = RL; a[a > RR] = RR
    return a

def keystream(shape, key, nonce):
    n = int(np.prod(shape))
    e = Cipher(algorithms.AES(key), modes.CTR(nonce)).encryptor()
    return np.frombuffer(e.update(b"\x00" * n), dtype=np.uint8).reshape(shape)

def sub420(p, filt=False):
    out = p.copy()
    for c in range(3):
        s = p[0::2, 0::2, c]
        if filt:
            r = scipy.signal.medfilt(s, 3)
            d = r.astype(int) - s.astype(int)
            s = s.copy(); idx = np.abs(d) > 100; s[idx] = r[idx]
        out[:, :, c] = np.repeat(np.repeat(s, 2, 1), 2, 0)[: p.shape[0], : p.shape[1]]
    return out

def encrypt(pt, key, nonce):
    return sub420((pt.astype(np.uint16) + keystream(pt.shape, key, nonce)).astype(np.uint8))

def read_result(data):
    """Their Python decoder: each component decoded alone, no chroma upsampling."""
    fn = os.path.join(TMP, f"b{os.getpid()}.jpg"); open(fn, "wb").write(data)
    im = read_dct(fn); parts = []
    for comp, qt, tag in ((im.Y, im.qt[0], "Y"), (im.Cb, im.qt[1], "Cb"), (im.Cr, im.qt[-1], "Cr")):
        f2 = fn + tag + ".jpg"; from_dct(Y=comp, qt=qt).write_dct(f2)
        parts.append(read_spatial(f2, dither_mode=0).spatial[..., 0])
    y, cb, cr = parts
    if y.shape[0] > cb.shape[0]:
        y = np.repeat(np.repeat(y[::2, ::2], 2, 1), 2, 0)
        cb = np.repeat(np.repeat(cb, 2, 1), 2, 0); cr = np.repeat(np.repeat(cr, 2, 1), 2, 0)
    H, W = y.shape
    pt = np.stack((y, cb[:H, :W], cr[:H, :W]), -1).astype(np.uint8)
    return np.array(Image.fromarray(pt, mode="YCbCr").convert("RGB"))

def decrypt(data, key, nonce):
    ct = read_result(data)
    return sub420((ct.astype(np.int16) - keystream(ct.shape, key, nonce)).astype(np.uint8), True)

_clip = None
def clip_feature(rgb):
    global _clip
    import torch, open_clip
    if _clip is None:
        m, _, pre = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai"); m.eval(); _clip = (m, pre)
    m, pre = _clip
    with torch.no_grad():
        f = m.encode_image(pre(Image.fromarray(rgb)).unsqueeze(0))[0].numpy().astype(np.float16).astype(np.float32)
    return f / np.linalg.norm(f)

def seal(rgb, key, mkey):
    """Returns (carrier RGB, side data). Side data = nonce, feature, HMAC (sent losslessly)."""
    pt = pre_process(rgb); nonce = os.urandom(16)
    f = clip_feature(pt); t = hmac.new(mkey, f.astype(np.float16).tobytes(), hashlib.sha256).digest()
    return encrypt(pt, key, nonce), (nonce, f, t), pt

def open_(data, side, key, mkey, tau=TAU, released_code=False):
    nonce, f, t = side
    ok_mac = hmac.compare_digest(t, hmac.new(mkey, f.astype(np.float16).tobytes(), hashlib.sha256).digest())
    p = decrypt(data, key, nonce)
    sim = float(f @ clip_feature(p))
    ok = ok_mac if released_code else (ok_mac and sim >= tau)
    return ok, p, sim
