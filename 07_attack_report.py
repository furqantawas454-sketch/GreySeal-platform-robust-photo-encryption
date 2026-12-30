"""Tables and figures of the attack (reads tables/attack_raw.json from 02_attack.py)."""
from common import *
from sklearn.metrics import roc_auc_score
D = json.load(open(os.path.join(HERE, "tables", "attack_raw.json")))
ph, rc = D["photos"], D["receipts"]
honest = np.array([r["honest_plain"] for r in ph])
rows = []; nums = {}
def line(name, v, ref=honest, auc=True):
    v = np.array(v)
    a = roc_auc_score(np.r_[np.ones(len(ref)), np.zeros(len(v))], np.r_[ref, v]) if auc else None
    return [name, len(v), f"{v.mean():.3f}", f"{100*np.mean(v>=0.74):.1f}", f"{100*np.mean(v>=0.80):.1f}", f"{100*np.mean(v>=0.90):.1f}", "--" if a is None else f"{a:.3f}"]
rows.append(line("Honest, upload only", [r["honest_none"] for r in ph], auc=False))
rows.append(line("Honest, $q=85$, plain decoder", honest, auc=False))
rows.append(line("Honest, $q=85$, smoothing decoder", [r["honest_fancy"] for r in ph], auc=False))
rows.append("MID")
for k, nm in (("F1_cover", "F1 dark box over the centre"), ("F2_text", "F2 word ``FAKE'' added"), ("F3_light", "F3 upper half brighter"), ("F4_paste", "F4 patch of another photo$^{*}$")):
    rows.append(line(nm, [r[k] for r in ph]))
rows.append("MID")
rh = np.array([r["honest"] for r in rc]); rf = np.array([r["forged"] for r in rc])
rows.append(line("Receipts, honest", rh, auc=False)); rows.append(line("F5 receipts, total changed$^{*}$", rf, ref=rh))
write_table("t_attack", "Share of honest and forged photos that BCH25 accepts.", "tab:attack",
            ["Case", "Photos", "Mean sim.", "$\\tau=0.74$", "$\\tau=0.80$", "$\\tau=0.90$", "AUC"], rows, align="lrrrrrr",
            group="& & & \\multicolumn{3}{c}{Accepted (\\%)} & \\\\ \\cmidrule(lr){4-6}",
            note=f"{len(ph)} photos (24 Kodak, 5 USC-SIPI, 200 COCO) and 50 synthetic receipts. Edits are made on the uploaded ciphertext, then the platform recompresses at $q=85$ (plain decoder, the case most favourable to BCH25). $^{{*}}$Known plaintext: the attacker knows the original pixels of the edited area. Mean sim.: CLIP cosine similarity to the sent feature. AUC: how well the similarity separates honest from forged photos (1 = perfectly). $\\tau=0.74$ is the threshold chosen in \\cite{{boldyreva2026}}. The released code accepts 100\\% in every row, because it does not use the similarity.")
for k, tag in (("F1_cover", "One"), ("F2_text", "Two"), ("F3_light", "Three"), ("F4_paste", "Four")):
    v = np.array([r[k] for r in ph]); setnum(**{f"Att{tag}": 100 * np.mean(v >= 0.74)})
setnum(AttFive=100 * np.mean(rf >= 0.74), AttHonest=100 * np.mean(honest >= 0.74), AttHonestFancy=100 * np.mean(np.array([r["honest_fancy"] for r in ph]) >= 0.74),
       AttNPhotos=len(ph), AttHonestNine=100 * np.mean(honest >= 0.9), AttMinAuc=min(float(r[-1]) for r in rows if r != "MID" and r[-1] != "--"))
# figure
fig = plt.figure(figsize=(W2, 3.6)); gt = fig.add_gridspec(1, 2, wspace=0.12, top=0.93, bottom=0.42); gb = fig.add_gridspec(1, 6, wspace=0.05, top=0.25, bottom=0.01, width_ratios=[1, 1, 1, 1, 1, 1.9])
ax = fig.add_subplot(gt[0, 0])
for v, lab, c, ls in ((honest, "honest", "k", "-"), ([r["F1_cover"] for r in ph], "F1 dark box", C1, "-"), ([r["F2_text"] for r in ph], "F2 text", C2, "--"),
                      ([r["F3_light"] for r in ph], "F3 brighter", C3, "-."), ([r["F4_paste"] for r in ph], "F4 pasted patch", C4, ":")):
    v = np.sort(v); ax.plot(v, 1 - np.arange(len(v)) / len(v), ls, c=c, label=lab, lw=1.2)
ax.axvline(0.74, c="0.4", lw=0.8); ax.text(0.745, 0.05, r"$\tau=0.74$", fontsize=7)
ax.set_xlabel("CLIP similarity"); ax.set_ylabel("Share with similarity $\\geq x$"); ax.legend(frameon=False, fontsize=7, loc="lower left"); ax.set_xlim(0.4, 1); ax.set_title(f"(a) {len(ph)} photos", loc="left")
ax = fig.add_subplot(gt[0, 1])
for v, lab, c, ls in ((rh, "honest receipts", "k", "-"), (rf, "F5 total changed", C2, "--")):
    v = np.sort(v); ax.plot(v, 1 - np.arange(len(v)) / len(v), ls, c=c, label=lab, lw=1.2)
ax.axvline(0.74, c="0.4", lw=0.8); ax.set_xlabel("CLIP similarity"); ax.set_xlim(0.4, 1); ax.legend(frameon=False, fontsize=7, loc="lower left"); ax.set_yticklabels([]); ax.set_title(f"(b) {len(rc)} receipts", loc="left")
ex = np.load(os.path.join(HERE, "tables", "attack_examples.npz"))
sims = [r for r in ph if r["img"] == "Kodim23"][0]
panels = [("orig", "original"), ("honest", f"honest, {sims['honest_plain']:.2f}"), ("cover", f"F1, {sims['F1_cover']:.2f}"), ("text", f"F2, {sims['F2_text']:.2f}"),
          ("paste", f"F4, {sims['F4_paste']:.2f}")]
for i, (k, t) in enumerate(panels):
    a = fig.add_subplot(gb[0, i]); a.imshow(ex[k]); a.set_xticks([]); a.set_yticks([]); a.set_title(t, fontsize=7)
sub = gb[0, 5].subgridspec(2, 1, hspace=0.55)
for k, (key_, t) in enumerate((("rec_orig", f"receipt, sealed (honest {rc[0]['honest']:.2f})"), ("rec_forged", f"F5, total changed, {rc[0]['forged']:.2f}"))):
    a = fig.add_subplot(sub[k]); a.imshow(ex[key_][452:518, 30:482]); a.set_xticks([]); a.set_yticks([]); a.set_title(t, fontsize=7)
fig.text(0.07, 0.27, "(c)", fontsize=10)
savefig(fig, "fig_attack")
