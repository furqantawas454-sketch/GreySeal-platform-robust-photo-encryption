"""GreySeal: encrypted photos that survive the JPEG recompression of photo platforms.

Everything is written into a grey image (luma only), in cells of 2x2 pixels, because the colour planes
of a JPEG file are subsampled and smoothed by most decoders.

Exact mode (GreySeal-E):
  photo -> AVIF (quality chosen to fill the carrier) -> AES-256-GCM (padded to the full capacity)
  -> Reed-Solomon RS(255,223), byte-interleaved -> Gray-coded symbols, L levels per cell.
  Decryption either returns the exact sealed AVIF file or rejects.
Tolerant mode (GreySeal-T):
  photo -> Y|Cb|Cr packed into one plane at reduced size, values kept in [M, 255-M]
  -> AES-CTR keystream added mod 256 -> one value per 2x2 cell (analog part).
  Tag: per 8x8 block of the plane, K values (mean + K-1 secret +-1 projections, new for every photo),
  each rounded on one of two grids shifted by D/2 (1 helper bit), HMAC per region of 4x4 blocks.
  Helper bits and region tags travel in a small exact-mode band on top of the carrier.
"""
import io, os, struct, zlib, hmac, hashlib
import numpy as np
from PIL import Image
from reedsolo import RSCodec, ReedSolomonError
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes

MAGIC = b"GS"
HDR_FMT = ">2sBBBHHHB12s"          # magic, version, mode, L, band rows, h, w, step*4, nonce
HDR_LEN = struct.calcsize(HDR_FMT) + 4
HDR_REP = 3                        # header repeated 3 times in 2-level cells
NSYM = 32                          # RS(255, 223)
RS = RSCodec(NSYM)

def kdf(key, nonce, label, n=32):
    return HKDF(hashes.SHA256(), n, salt=nonce, info=label).derive(key)

# ------------------------------------------------------------------ cells and symbols
def levels(L):
    return np.round(np.linspace(8, 247, L))

def to_cells(sym_vals, rows, cols):
    """sym_vals: grey value per cell (raster order) -> image of 2x2 cells."""
    g = np.zeros(rows * cols); g[: len(sym_vals)] = sym_vals
    g = g.reshape(rows, cols)
    return np.repeat(np.repeat(g, 2, 0), 2, 1).astype(np.uint8)

def cell_means(img):
    H, W = img.shape[0] // 2 * 2, img.shape[1] // 2 * 2
    return img[:H, :W].astype(float).reshape(H // 2, 2, W // 2, 2).mean((1, 3))

def bits_to_symbols(bits, b):
    bits = np.concatenate([bits, np.zeros((-len(bits)) % b, np.uint8)]).reshape(-1, b)
    s = bits.dot(1 << np.arange(b - 1, -1, -1))
    return s ^ (s >> 1)                                      # Gray code

def symbols_to_bits(s, b):
    g = s.copy(); shift = s >> 1
    while shift.any():
        g ^= shift; shift >>= 1
    return ((g[:, None] >> np.arange(b - 1, -1, -1)) & 1).astype(np.uint8).ravel()

# ------------------------------------------------------------------ header
def pack_header(mode, L, rows, h, w, step, nonce):
    body = struct.pack(HDR_FMT, MAGIC, 1, mode, L, rows, h, w, int(round(step * 4)), nonce)
    return body + struct.pack(">I", zlib.crc32(body))

def unpack_header(raw):
    body, crc = raw[:-4], struct.unpack(">I", raw[-4:])[0]
    if zlib.crc32(body) != crc: return None
    m, ver, mode, L, rows, h, w, st4, nonce = struct.unpack(HDR_FMT, body)
    if m != MAGIC: return None
    return dict(mode=mode, L=L, rows=rows, h=h, w=w, step=st4 / 4, nonce=nonce)

HDR_CELLS = HDR_LEN * 8 * HDR_REP

# ------------------------------------------------------------------ exact band
def capacity(rows_px, cols_px, L):
    """Number of plaintext bytes (before AES-GCM tag) that fit into a band of rows_px x cols_px."""
    cells = (rows_px // 2) * (cols_px // 2) - HDR_CELLS
    nbytes = cells * int(np.log2(L)) // 8
    ncw = nbytes // 255
    return ncw * (255 - NSYM) - 16, ncw

def band_rows_for(nbytes, cols_px, L):
    r = 2
    while capacity(r, cols_px, L)[0] < nbytes: r += 2
    return r

def encode_band(plain, key, nonce, cols_px, L, rows_px=None, mode=0, h=0, w=0, step=0.0):
    """AES-GCM seal of `plain` (padded to the band capacity), RS, interleave, cells. Returns uint8 image."""
    rows_px = rows_px or band_rows_for(len(plain) + 4, cols_px, L)
    cap, ncw = capacity(rows_px, cols_px, L)
    if len(plain) + 4 > cap: raise ValueError("payload too large")
    hdr = pack_header(mode, L, rows_px, h, w, step, nonce)
    pt = struct.pack(">I", len(plain)) + plain
    pt += b"\x00" * (cap - len(pt))                          # padding hides the true length
    ct = AESGCM(kdf(key, nonce, b"gcm")).encrypt(nonce, pt, hdr)
    cws = np.frombuffer(b"".join(bytes(RS.encode(ct[i * 223:(i + 1) * 223])) for i in range(ncw)), np.uint8)
    inter = cws.reshape(ncw, 255).T.ravel()                  # byte interleaving across code words
    b = int(np.log2(L))
    sym = bits_to_symbols(np.unpackbits(inter), b)
    hbits = np.tile(np.unpackbits(np.frombuffer(hdr, np.uint8)), HDR_REP)
    vals = np.concatenate([np.where(hbits == 1, 215.0, 40.0), levels(L)[sym]])
    spare = (rows_px // 2) * (cols_px // 2) - len(vals)             # unused cells get random levels
    vals = np.concatenate([vals, levels(L)[np.frombuffer(os.urandom(spare), np.uint8) % L]])
    return to_cells(vals, rows_px // 2, cols_px // 2)

def read_header(img):
    m = cell_means(img).ravel()[:HDR_CELLS]
    hb = (m > 127.5).astype(np.uint8).reshape(HDR_REP, -1)
    maj = (hb.sum(0) >= 2).astype(np.uint8)
    return unpack_header(np.packbits(maj).tobytes())

def decode_band(img, key):
    """Returns (header, plaintext or None, info). Rejects on header, RS or AES-GCM failure."""
    hdr = read_header(img)
    if hdr is None: return None, None, {"why": "header"}
    rows_px, L = hdr["rows"], hdr["L"]; cols_px = img.shape[1] // 2 * 2
    cap, ncw = capacity(rows_px, cols_px, L)
    m = cell_means(img[:rows_px]).ravel()[HDR_CELLS:]
    lv = levels(L); b = int(np.log2(L))
    nsym = int(np.ceil(ncw * 255 * 8 / b))
    sym = np.argmin(np.abs(m[:nsym, None] - lv[None]), 1)
    by = np.packbits(symbols_to_bits(sym, b)[: ncw * 255 * 8])
    cws = by.reshape(255, ncw).T
    ct = bytearray(); nfix = 0
    for cw in cws:
        try:
            dec, _, errpos = RS.decode(bytes(cw)); nfix += len(errpos); ct += dec
        except ReedSolomonError:
            return hdr, None, {"why": "rs"}
    raw = pack_header(hdr["mode"], L, rows_px, hdr["h"], hdr["w"], hdr["step"], hdr["nonce"])
    try:
        pt = AESGCM(kdf(key, hdr["nonce"], b"gcm")).decrypt(hdr["nonce"], bytes(ct), raw)
    except Exception:
        return hdr, None, {"why": "gcm"}
    n = struct.unpack(">I", pt[:4])[0]
    return hdr, pt[4:4 + n], {"why": "ok", "rs_fixed": nfix}

# ------------------------------------------------------------------ exact mode
def fit_codec(rgb, budget, fmt="AVIF"):
    """Highest quality whose file fits into `budget` bytes."""
    im = Image.fromarray(rgb); lo, hi, best = 1, 100, None
    while lo <= hi:
        q = (lo + hi) // 2; b = io.BytesIO()
        im.save(b, fmt, quality=q) if fmt != "JPEG" else im.save(b, fmt, quality=q, subsampling=2)
        if b.tell() <= budget: best = (q, b.getvalue()); lo = q + 1
        else: hi = q - 1
    if best is None: raise ValueError("budget too small")
    return best

def seal_exact(rgb, key, carrier_hw, L=8, fmt="AVIF"):
    Hc, Wc = carrier_hw[0] // 2 * 2, carrier_hw[1] // 2 * 2
    nonce = os.urandom(12)
    cap, _ = capacity(Hc, Wc, L)
    q, data = fit_codec(rgb, cap - 4 - 1, fmt)
    plain = bytes([{"AVIF": 0, "WEBP": 1, "JPEG": 2}[fmt]]) + data
    car = encode_band(plain, key, nonce, Wc, L, rows_px=Hc, mode=0, h=rgb.shape[0], w=rgb.shape[1])
    return car, {"quality": q, "bytes": len(data), "capacity": cap}

def open_exact(img, key):
    hdr, plain, info = decode_band(img, key)
    if plain is None: return None, info
    return np.array(Image.open(io.BytesIO(plain[1:])).convert("RGB")), info

# ------------------------------------------------------------------ tolerant mode
M = 16; B = 8; K = 6; R = 4

def to_plane(rgb, hw):
    h, w = hw
    ycc = np.array(Image.fromarray(rgb).resize((w, h), Image.LANCZOS).convert("YCbCr"))
    cb = np.array(Image.fromarray(ycc[..., 1]).resize((w // 2, h // 2), Image.BOX))
    cr = np.array(Image.fromarray(ycc[..., 2]).resize((w // 2, h // 2), Image.BOX))
    return np.vstack([ycc[..., 0], np.hstack([cb, cr])]).clip(M, 255 - M).astype(np.uint8)

def from_plane(plane, hw, out_hw=None):
    h, w = hw
    Y = plane[:h]; cb = plane[h:, : w // 2]; cr = plane[h:, w // 2:]
    up = lambda c: np.array(Image.fromarray(c).resize((w, h), Image.BICUBIC))
    rgb = np.array(Image.fromarray(np.stack([Y, up(cb), up(cr)], -1), "YCbCr").convert("RGB"))
    if out_hw: rgb = np.array(Image.fromarray(rgb).resize((out_hw[1], out_hw[0]), Image.BICUBIC))
    return rgb

def ctr(shape, key, nonce):
    n = int(np.prod(shape))
    e = Cipher(algorithms.AES(kdf(key, nonce, b"ctr")), modes.CTR(b"\x00" * 16)).encryptor()
    return np.frombuffer(e.update(b"\x00" * n), np.uint8).reshape(shape)

def patterns(key, nonce):
    seed = int.from_bytes(kdf(key, nonce, b"pat", 8), "big")
    r = np.random.default_rng(seed)
    return np.concatenate([np.ones((1, B, B)), r.choice([-1.0, 1.0], size=(K - 1, B, B))]) / (B * B)

def block_values(plane, P):
    H, W = plane.shape
    bl = plane[: H // B * B, : W // B * B].astype(float).reshape(H // B, B, W // B, B).transpose(0, 2, 1, 3)
    return np.einsum("ijab,kab->ijk", bl, P)

def round_select(v, D):
    f0 = np.abs((v / D) % 1 - 0.5); f1 = np.abs(((v - D / 2) / D) % 1 - 0.5)
    hb = (f1 < f0).astype(np.uint8)
    return hb, np.floor((v - hb * D / 2) / D).astype(np.int32)

def round_again(v, hb, D):
    return np.floor((v - hb * D / 2) / D).astype(np.int32)

def region_tags(key, nonce, idx):
    mk = kdf(key, nonce, b"mac"); bh, bw, _ = idx.shape; out = {}
    for i in range((bh + R - 1) // R):
        for j in range((bw + R - 1) // R):
            blk = np.ascontiguousarray(idx[i * R:(i + 1) * R, j * R:(j + 1) * R])
            out[(i, j)] = hmac.new(mk, struct.pack(">HH", i, j) + blk.tobytes(), hashlib.sha256).digest()[:8]
    return out

def tolerant_size(carrier_hw, aspect, Lband=8):
    """Largest plane size (h, w), h/w close to the photo's aspect, that fits with its band."""
    Hc, Wc = carrier_hw; Wc = Wc // 2 * 2
    best = None
    for w in range(16, 4096, 16):
        h = max(16, int(round(aspect * w / 16)) * 16)
        need = 1.5 * h * w                                   # analog cells
        rows = band_rows_for(side_bytes((h, w)) + 4, Wc, Lband)
        if need > ((Hc - rows) // 2) * (Wc // 2): break
        best = (h, w)
    return best

def side_bytes(hw):
    h, w = hw; bh, bw = (3 * h // 2) // B, w // B
    nreg = ((bh + R - 1) // R) * ((bw + R - 1) // R)
    return (bh * bw * K + 7) // 8 + 8 * nreg

def seal_tolerant(rgb, key, carrier_hw, D=6.0, Lband=8):
    Hc, Wc = carrier_hw[0] // 2 * 2, carrier_hw[1] // 2 * 2
    h, w = tolerant_size((Hc, Wc), rgb.shape[0] / rgb.shape[1], Lband)
    nonce = os.urandom(12)
    plane = to_plane(rgb, (h, w))
    analog = (plane.astype(np.uint16) + ctr(plane.shape, key, nonce)).astype(np.uint8)
    v = block_values(plane, patterns(key, nonce)); hb, idx = round_select(v, D)
    tags = region_tags(key, nonce, idx)
    side = np.packbits(hb.ravel()).tobytes() + b"".join(tags[k] for k in sorted(tags))
    band = encode_band(side, key, nonce, Wc, Lband, mode=1, h=h, w=w, step=D)
    rows = (Hc - band.shape[0]) // 2
    body = to_cells(np.concatenate([analog.ravel().astype(float),
                    np.random.default_rng().integers(0, 256, rows * (Wc // 2) - analog.size)]), rows, Wc // 2)
    return np.vstack([band, body]), {"hw": (h, w), "plane": plane, "band_rows": band.shape[0]}

def open_tolerant(img, key):
    """Returns (rgb at plane size or None, set of bad regions, info)."""
    hdr, side, info = decode_band(img, key)
    if side is None: return None, None, info
    h, w, D, nonce = hdr["h"], hdr["w"], hdr["step"], hdr["nonce"]
    Wc = img.shape[1] // 2 * 2; body = img[hdr["rows"]:, :Wc].astype(float)
    body = body[: body.shape[0] // 2 * 2]
    a = body.reshape(body.shape[0] // 2, 2, Wc // 2, 2)
    ang = a / 256 * 2 * np.pi                                 # circular mean of the 4 copies
    m = (np.angle(np.exp(1j * ang).mean((1, 3))) / (2 * np.pi) * 256) % 256
    m = m.ravel()[: (3 * h // 2) * w].reshape(3 * h // 2, w)
    p = (m - ctr(m.shape, key, nonce)) % 256
    bh, bw = (3 * h // 2) // B, w // B
    nb = bh * bw * K
    hb = np.unpackbits(np.frombuffer(side[: (nb + 7) // 8], np.uint8))[:nb].reshape(bh, bw, K)
    tagb = side[(nb + 7) // 8:]
    idx2 = round_again(block_values(p, patterns(key, nonce)), hb, D)
    t2 = region_tags(key, nonce, idx2)
    keys = sorted(t2); sent = {k: tagb[8 * i: 8 * i + 8] for i, k in enumerate(keys)}
    bad = {k for k in keys if not hmac.compare_digest(sent[k], t2[k])}
    plane = p.clip(0, 255).round().astype(np.uint8)
    return plane, bad, {"why": "ok", "hw": (h, w), "rs_fixed": info.get("rs_fixed", 0)}
