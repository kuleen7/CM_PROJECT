"""Exploratory contrasts (NOT pre-registered) that separate the two cleaning effects.
   python scripts/extra_stats.py test_v1_indic-open"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from clinicmix import stats, scoring
from clinicmix.config import RESULTS

tag = sys.argv[1] if len(sys.argv) > 1 else "test_v1_indic-open"
df = pd.read_csv(RESULTS / tag / "per_recording.csv")


def rows(d, s):
    return d[d.system == s].sort_values("id").to_dict("records")


def contrast(name, a, b, d, key="cp_err"):
    r = stats.paired_bootstrap(rows(d, a), rows(d, b), key_err=key)
    return {"contrast": name, "diff_pts": round(r["diff"] * 100, 2), "ci95": [round(r["lo"] * 100, 2), round(r["hi"] * 100, 2)], "excludes_zero": r["excludes_zero"]}


out = []
for label, d in [("all 72 mixes", df), ("SNR 6 dB (24)", df[df.snr_db == 6]), ("SNR 12 dB (24)", df[df.snr_db == 12]), ("SNR 20 dB (24)", df[df.snr_db == 20])]:
    for name, a, b in [("cleaning the WORDS audio (raw splitter): clean-words minus raw-words", "own__raw__clean", "own__raw__raw"),
                       ("cleaning the WHO audio (raw words): clean-who minus raw-who", "own__clean__raw", "own__raw__raw"),
                       ("predicted best minus clean nothing", "own__clean__raw", "own__raw__raw"),
                       ("predicted best minus clean everything", "own__clean__raw", "own__clean__clean")]:
        out.append({"subset": label, **contrast(name, a, b, d)})
# wrong-speaker words among correctly recognised words (attribution only)
for label, d in [("all", df), ("SNR 6", df[df.snr_db == 6])]:
    for s in ["own__raw__raw", "own__clean__raw"]:
        g = d[d.system == s]
        out.append({"subset": label, "contrast": f"wrong-speaker rate {s}", "value_pct": round(100 * g.att_wrong.sum() / max(g.att_committed.sum(), 1), 2)})
res = pd.DataFrame(out)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 90)
print(res.to_string(index=False))
res.to_csv(RESULTS / tag / "extra_contrasts.csv", index=False)

# by overlap and speakers, cpWER of the 2x2 + oracle + floor
for by in ["overlap_ratio_bin", "n_speakers"]:
    d = df.copy()
    d["overlap_ratio_bin"] = pd.cut(d.overlap_ratio, [-1, 0.05, 0.10, 1.0], labels=["<5%", "5-10%", ">10%"])
    piv = {}
    for (g, s), x in d.groupby([by, "system"]):
        piv.setdefault(s, {})[g] = round(100 * scoring.rates(x.to_dict("records"))["cpWER"], 1)
    print(f"\ncpWER by {by}"); print(pd.DataFrame(piv).T.to_string())
