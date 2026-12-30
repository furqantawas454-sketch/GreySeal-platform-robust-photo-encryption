"""Usual statistical tests of the carrier, key sensitivity and differential tests."""
from common import *
import greyseal as gs
from channel import platform, grey

key = os.urandom(32)
TEST = ["Peppers_512", "Baboon_512", "Airplane_512", "Fruits_512", "Astronaut_512", "Kodim04", "Kodim14", "Kodim15", "Kodim18", "Kodim23"]

def symbols(car, L=8):
    m = gs.cell_means(car).ravel()[gs.HDR_CELLS:]
    return np.argmin(np.abs(m[:, None] - gs.levels(L)[None]), 1)

def analog(car, info):
    h, w = info["hw"]; Wc = car.shape[1] // 2 * 2
    return gs.cell_means(car[info["band_rows"]:]).ravel()[: (3 * h // 2) * w].reshape(3 * h // 2, w).round().astype(np.uint8)

def ent(x, L):
    p = np.bincount(x.ravel(), minlength=L) / x.size; p = p[p > 0]; return float(-(p * np.log2(p)).sum())
def chi(x, L):
    o = np.bincount(x.ravel(), minlength=L); e = x.size / L; return float(((o - e) ** 2 / e).sum())
from scipy.stats import chi2

rows_s = []; rows_a = []; ents_s = []; ents_a = []; cors = []; passes = 0
for name in TEST:
    rgb = load(name); H, W, _ = rgb.shape
    ce, _ = gs.seal_exact(rgb, key, (H, W)); s = symbols(ce)
    cols = W // 2; s2 = s[: (len(s) // cols) * cols].reshape(-1, cols)
    ct, ti = gs.seal_tolerant(rgb, key, (H, W)); a = analog(ct, ti)
    cs = corr_all(s2); ca = corr_all(a); cors += list(cs.values()) + list(ca.values())
    es, ea = ent(s, 8), ent(a, 256); ents_s.append(es); ents_a.append(ea)
    xs, xa = chi(s, 8), chi(a, 256); passes += int(xs < chi2.ppf(0.95, 7)) + int(xa < chi2.ppf(0.95, 255))
    rows_s.append([name.replace("_512", ""), f"{es:.5f}", f"{xs:.1f}", fmt(cs["H"]), fmt(cs["V"]), fmt(cs["D"])])
    rows_a.append([name.replace("_512", ""), f"{ea:.4f}", f"{xa:.1f}", fmt(ca["H"]), fmt(ca["V"]), fmt(ca["D"])])
    if name == "Kodim23": ex = (rgb, ce, ct, s, a)
    if name == "Peppers_512": setnum(PepHT=fmt(ca["H"]), PepVT=fmt(ca["V"]), PepDT=fmt(ca["D"]), PepCellsT=int(a.size))
write_table("t_stats", "Statistics of the carriers of ten photos.", "tab:stats",
            ["Photo", "Entropy", "$\\chi^2$", "Corr.\\ H", "Corr.\\ V", "Corr.\\ D", "Entropy", "$\\chi^2$", "Corr.\\ H", "Corr.\\ V", "Corr.\\ D"],
            [rs + ra[1:] for rs, ra in zip(rows_s, rows_a)], align="lrrrrrrrrrr",
            group="& \\multicolumn{5}{c}{GreySeal-E (symbols, $L=8$)} & \\multicolumn{5}{c}{GreySeal-T (analog cells)} \\\\ \\cmidrule(lr){2-6}\\cmidrule(lr){7-11}",
            note=f"Entropy in bits per cell; the largest possible value is 3 for 8 levels and 8 for 256 values. $\\chi^2$ test with 7 and 255 degrees of freedom; 5\\% limits 14.07 and 293.2. Corr.: correlation of neighbouring cells, horizontal, vertical and diagonal.")
setnum(EntS=np.mean(ents_s), EntA=np.mean(ents_a), ChiPassSec=int(passes), CorrMaxSec=fmt(max(np.abs(cors))))
np.savez_compressed(os.path.join(HERE, "tables", "sec_examples.npz"), rgb=ex[0], ce=ex[1], ct=ex[2], s=ex[3], a=ex[4])

# key sensitivity: every one of the 256 key bits
rgb = load("Kodim23"); H, W, _ = rgb.shape
ce, _ = gs.seal_exact(rgb, key, (H, W)); ct, ti = gs.seal_tolerant(rgb, key, (H, W))
ge, gt = grey(platform(ce, 85)), grey(platform(ct, 85))
rej_e = rej_t = 0; ps = []
hdr = gs.read_header(gt); h, w = hdr["h"], hdr["w"]
a = gs.cell_means(gt[hdr["rows"]:]).ravel()[: (3 * h // 2) * w].reshape(3 * h // 2, w)
ref = gs.from_plane(ti["plane"], (h, w))
for bit in range(256):
    k2 = bytearray(key); k2[bit // 8] ^= 1 << (bit % 8); k2 = bytes(k2)
    rej_e += gs.open_exact(ge, k2)[0] is None
    rej_t += gs.open_tolerant(gt, k2)[0] is None
    p = ((a - gs.ctr(a.shape, k2, hdr["nonce"])) % 256).round().astype(np.uint8)   # analog part read with the wrong key
    ps.append(psnr(gs.from_plane(p, (h, w)), ref))
setnum(KeyRejE=rej_e, KeyRejT=rej_t, KeyPsnrMax=max(ps))
print("key", rej_e, rej_t, max(ps), flush=True)

# differential: one bit of one pixel changed, new nonce (normal use)
rows = []; nps = []; ups = []; nse = []
for name in TEST:
    rgb = load(name); H, W, _ = rgb.shape; r2 = rgb.copy(); r2[H // 2, W // 2, 0] ^= 1
    c1, i1 = gs.seal_tolerant(rgb, key, (H, W)); c2, i2 = gs.seal_tolerant(r2, key, (H, W))
    n_, u_ = npcr_uaci(analog(c1, i1), analog(c2, i2)); nps.append(n_); ups.append(u_)
    e1, _ = gs.seal_exact(rgb, key, (H, W)); e2, _ = gs.seal_exact(r2, key, (H, W))
    nse.append(100 * float(np.mean(symbols(e1) != symbols(e2))))
    rows.append([name.replace("_512", ""), f"{n_:.4f}", f"{u_:.4f}", f"{nse[-1]:.2f}"])
write_table("t_npcr", "Change of the carrier when one bit of one pixel of the photo changes.", "tab:npcr",
            ["Photo", "NPCR, T (\\%)", "UACI, T (\\%)", "Changed symbols, E (\\%)"], rows, align="lrrr",
            note="Each photo is sealed twice with the same key, as in normal use with a new random nonce each time. For 8 equally likely symbols the expected share of changed symbols is 87.5\\%; for 256 values the ideal NPCR and UACI are 99.6094\\% and 33.4635\\%.")
setnum(NpcrLo=f"{min(nps):.4f}", NpcrHi=f"{max(nps):.4f}", UaciLo=f"{min(ups):.4f}", UaciHi=f"{max(ups):.4f}", SymChLo=f"{min(nse):.2f}", SymChHi=f"{max(nse):.2f}")

# special images
rows = []
for nm, img in (("Black", np.zeros((512, 512, 3), np.uint8)), ("White", np.full((512, 512, 3), 255, np.uint8)),
                ("Checkerboard", ((np.indices((512, 512)) // 32).sum(0) % 2 * 255).astype(np.uint8)[..., None].repeat(3, 2))):
    e, _ = gs.seal_exact(img, key, (512, 512)); s = symbols(e)
    t, ti = gs.seal_tolerant(img, key, (512, 512)); a = analog(t, ti)
    rows.append([nm, f"{ent(s, 8):.5f}", f"{chi(s, 8):.1f}", f"{ent(a, 256):.4f}", f"{chi(a, 256):.1f}", fmt(corr_all(a)["H"])])
write_table("t_special", "Carriers of special images.", "tab:special",
            ["Image", "Entropy, E", "$\\chi^2$, E", "Entropy, T", "$\\chi^2$, T", "Corr.\\ H, T"], rows, align="lrrrrr",
            note="Images of 512$\\times$512 pixels. E: symbols of the exact mode; T: analog cells of the tolerant mode.")
print("done", flush=True)
