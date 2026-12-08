"""Tables, figures and the pre-registered H1 test from per_recording.csv."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import scoring, stats
from .config import RESULTS

NAMES = {
    "whisper_alone": "Whisper alone (no speaker info)",
    "oracle__raw__raw": "True turn times (upper bound)",
    "own__raw__raw": "Clean nothing",
    "own__clean__raw": "Clean for WHO, raw for WORDS (predicted best)",
    "own__raw__clean": "Raw for who, clean for words",
    "own__clean__clean": "Clean everything",
    "pyannote__raw__raw": "pyannote: clean nothing",
    "pyannote__clean__raw": "pyannote: clean for WHO, raw for WORDS",
    "pyannote__raw__clean": "pyannote: raw for who, clean for words",
    "pyannote__clean__clean": "pyannote: clean everything",
}


def rows_of(df, system):
    g = df[df.system == system].sort_values("id")
    return g.to_dict("records")


def summary(df, by=None):
    out = []
    keys = ["system"] + ([by] if by else [])
    for k, g in df.groupby(keys):
        r = scoring.rates(g.to_dict("records"))
        pt, lo, hi = stats.boot_ci(g.to_dict("records"))
        out.append({**dict(zip(keys, k if isinstance(k, tuple) else (k,))), "n_mixes": len(g),
                    "cpWER": r["cpWER"], "cpWER_lo": lo, "cpWER_hi": hi, "WER": r["WER"],
                    "attribution_penalty": r["attribution_penalty"], "wrong_speaker_rate": r["wrong_speaker_rate"],
                    "coverage": r["coverage"]})
    return pd.DataFrame(out)


def h1_test(df, snr=None, pred="own__clean__raw", others=("own__clean__clean", "own__raw__raw")):
    """Pre-registered rule: 'predicted best' beats BOTH 'clean everything' and 'clean nothing' at high noise,
    with a paired-bootstrap 95% interval for the cpWER difference that excludes zero."""
    d = df if snr is None else df[df.snr_db <= snr]
    res = {}
    for o in others:
        a, b = rows_of(d, pred), rows_of(d, o)
        if not a or len(a) != len(b):
            continue
        res[o] = stats.paired_bootstrap(a, b)      # diff = pred - other (negative = pred better)
    res["supported"] = bool(res) and all(v["hi"] < 0 for v in res.values() if isinstance(v, dict))
    return res


def to_md(df, cols, floatfmt=3):
    d = df[cols].copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: f"{v * 100:.1f}%")
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.values)


def make(tag, snr_high=0):
    d = RESULTS / tag
    df = pd.read_csv(d / "per_recording.csv")
    df["system_name"] = df.system.map(lambda s: NAMES.get(s, s))
    S = summary(df)
    S["system"] = S.system.map(lambda s: NAMES.get(s, s))
    md = ["# Results: " + tag, "", "## All mixes", to_md(S, ["system", "n_mixes", "cpWER", "WER", "attribution_penalty", "wrong_speaker_rate", "coverage"])]
    for by in ["lang", "snr_db", "n_speakers"]:
        s = summary(df, by)
        s["system"] = s.system.map(lambda x: NAMES.get(x, x))
        md += ["", f"## By {by}", to_md(s, ["system", by, "n_mixes", "cpWER", "WER", "wrong_speaker_rate"])]
    h = h1_test(df, snr=snr_high)
    md += ["", f"## H1 (pre-registered) at SNR <= {snr_high} dB", "```", json.dumps(h, indent=1), "```"]
    (d / "report.md").write_text("\n".join(md), encoding="utf8")
    (d / "h1.json").write_text(json.dumps(h, indent=1))

    # figure: cpWER vs SNR per system
    fig, ax = plt.subplots(figsize=(7, 4.2))
    s = summary(df, "snr_db")
    for sysname, g in s.groupby("system"):
        g = g.sort_values("snr_db")
        ax.errorbar(g.snr_db, g.cpWER * 100, yerr=[(g.cpWER - g.cpWER_lo) * 100, (g.cpWER_hi - g.cpWER) * 100],
                    marker="o", capsize=3, label=NAMES.get(sysname, sysname))
    ax.set_xlabel("SNR (dB)  ←noisier"); ax.set_ylabel("cpWER (%)"); ax.invert_xaxis(); ax.grid(alpha=.3)
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(d / "cpwer_vs_snr.png", dpi=160)
    print((d / "report.md").read_text(encoding="utf8")[:3000])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--snr-high", type=float, default=0)
    a = ap.parse_args(); make(a.tag, a.snr_high)
