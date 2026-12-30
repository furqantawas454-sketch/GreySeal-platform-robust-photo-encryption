"""Model of a photo platform. The sender saves the carrier as a JPEG file (quality 95, 4:2:0).
The platform decodes it, optionally rescales it, and saves it again at quality q (4:2:0).
libjpeg's default decoder smooths the colour planes ("fancy upsampling"); some decoders do not."""
import io, os, tempfile
import numpy as np, jpeglib
from PIL import Image

TMP = tempfile.mkdtemp(prefix="ch_")

def jpeg_bytes(arr, q, subsampling=2):
    b = io.BytesIO(); Image.fromarray(arr).save(b, "JPEG", quality=q, subsampling=subsampling); return b.getvalue()

def decode(data, fancy=True):
    fn = os.path.join(TMP, f"d{os.getpid()}.jpg"); open(fn, "wb").write(data)
    return jpeglib.read_spatial(fn, flags=[] if fancy else ["-DO_FANCY_UPSAMPLING"]).spatial

def platform(arr, q=85, fancy=True, up_q=95, scale=None):
    """Returns the JPEG bytes that a receiver downloads. arr: HxW (grey) or HxWx3 uint8."""
    if arr.ndim == 2: arr = np.stack([arr] * 3, -1)
    data = jpeg_bytes(arr, up_q)
    if q is None: return data
    a = decode(data, fancy)
    if a.ndim == 3 and a.shape[2] == 1: a = a[..., 0]
    if scale is not None:
        h, w = a.shape[:2]
        a = np.array(Image.fromarray(a).resize((round(w * scale), round(h * scale)), Image.LANCZOS))
    return jpeg_bytes(a, q)

def grey(data):
    """Receiver side for grey carriers: plain decode, luma only."""
    return np.array(Image.open(io.BytesIO(data)).convert("L"))
