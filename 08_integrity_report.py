"""Tables and figure of the integrity tests (reads tables/integrity_raw.json from 04_integrity.py)."""
from common import *
D = json.load(open(os.path.join(HERE, "tables", "integrity_raw.json")))
n = len(IMAGES)
names = {"cover": "dark box over the centre", "text": "word ``FAKE''", "splice": "patch of another carrier", "cells1": "1 random cell changed",
         "cells50": "50 random cells changed", "cells500": "500 random cells changed", "header": "40 header pixels inverted"}
rows = [[names[k], v["rejected"], v["original"], v["other"]] for k, v in D["E"].items()]
write_table("t_integE", "Outcome of forged edits against the exact mode.", "tab:integE", ["Edit of the carrier", "Rejected", "Exact original", "Other photo"], rows,
            note=f"{n} photos, platform quality 85 after the edit. ``Other photo'' would be any output that differs from the sealed file; it never occurred.")
Ds = ["4.0", "6.0", "8.0", "10.0"]
tn = {"cover": "dark box over the centre", "text": "word ``FAKE''", "digit": "one dark digit", "zero-mean text": "``FAKE'' as $\\pm40$ checkerboard",
      "paste": "patch of another photo", "blemish": "$4\\times4$ spot, $-20$", "colour": "$C_b$ of left half $+30$"}
rows = [[tn[k]] + [D["T"][d][k] for d in Ds] for k in tn]
rows.append("MID")
for q in ("85", "75", "70", "60"):
    rows.append([f"honest photo accepted, $q={q}$"] + [D["HON"][d][q] for d in Ds])
rows.append(["changed regions found (\\%)"] + [f"{100*D['HON'][d]['map']:.1f}" for d in Ds])
write_table("t_integT", "Edits detected by the tolerant mode and honest photos accepted, for four step sizes $D$.", "tab:integT",
            ["Case", "$D=4$", "$D=6$", "$D=8$", "$D=10$"], rows,
            note=f"Counts out of {n} photos. Edits are added to the encrypted plane values (for the patch the attacker knows the plaintext of that area), then the carrier goes through the platform at $q=85$. Last row: share of the regions touched by the dark box, text, digit and patch edits that are marked as changed.")
setnum(IntN=n, IntEOther=sum(v["other"] for v in D["E"].values()), TolHonSixty=D["HON"]["6.0"]["60"], TolHonSixtyEight=D["HON"]["8.0"]["60"],
       TolBlemTen=D["T"]["10.0"]["blemish"], TolHonSeventyFour=D["HON"]["4.0"]["75"])
S = D["sweep"]; r = np.array(S["rms"])
fig, ax = plt.subplots(figsize=(W1, 2.5))
ax.plot(r, S["theo"], "-", c="k", lw=1, label="model, Theorem 2(iii)")
ax.plot(r, S["meas"]["spread"], "o", c=C1, ms=4, mfc="none", label="spread zero-mean edit")
ax.plot(r, S["meas"]["sparse"], "s", c=C2, ms=3.5, mfc="none", label="4 changed pixels")
ax.set_xscale("log"); ax.set_xlabel("RMS of the edit in one block (grey levels)"); ax.set_ylabel("Block not marked"); ax.legend(frameon=False, fontsize=7, loc="lower left")
ax.set_ylim(0, 1.02); ax.set_xticks([0.5, 1, 2, 4, 8, 16]); ax.set_xticklabels(["0.5", "1", "2", "4", "8", "16"])
savefig(fig, "fig_sweep")
i8 = int(np.argmin(np.abs(r - 8))); setnum(SweepEight=100 * S["meas"]["spread"][i8], SweepSixteen=100 * S["meas"]["spread"][-1])
