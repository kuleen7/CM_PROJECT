"""Render the 60-second demo: true turns on top, system output below, wrong-speaker words in red."""
from __future__ import annotations

import html

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from . import scoring

COL = {"doctor": "#2a6fbb", "patient": "#e08a1e", "relative": "#2a9d8f"}
BAD, GREY = "#c62828", "#9e9e9e"


def lanes(truth, hyp, out_png, title=""):
    ws, status, mapping = scoring.word_status(truth["turns"], hyp)
    roles = [r for r in ("doctor", "patient", "relative") if any(t["speaker"] == r for t in truth["turns"])]
    fig, ax = plt.subplots(2, 1, figsize=(11, 4.6), sharex=True, gridspec_kw={"hspace": 0.35})
    for t in truth["turns"]:
        y = roles.index(t["speaker"])
        ax[0].add_patch(Rectangle((t["start"], y - .35), t["end"] - t["start"], .7, color=COL[t["speaker"]], alpha=.85, lw=0))
    ax[0].set_title("What really happened (true speaker turns)", loc="left", fontsize=10)
    for w, s in zip(ws, status):
        spk = mapping.get(w["speaker"])
        y = roles.index(spk) if spk in roles else len(roles)
        c = {"ok": COL.get(spk, GREY), "wrong_speaker": BAD, "unsure": "#bdbdbd", "recognition_error": "#e0e0e0"}[s]
        ax[1].plot([w["start"]] * 2, [y - .3, y + .3], color=c, lw=2.2 if s == "wrong_speaker" else 1.4)
    ax[1].set_title("What the system wrote (red = right word, WRONG person)", loc="left", fontsize=10)
    for a in ax:
        a.set_yticks(range(len(roles) + (a is ax[1])))
        a.set_yticklabels(roles + (["?"] if a is ax[1] else []), fontsize=9)
        a.set_ylim(-.6, len(roles) - .4 + (a is ax[1]))
        a.grid(axis="x", alpha=.25)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    ax[1].set_xlabel("seconds")
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.savefig(out_png, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return {"wrong_speaker_words": status.count("wrong_speaker"), "ok": status.count("ok"), "unsure": status.count("unsure"),
            "recognition_error": status.count("recognition_error"), "n": len(status)}


def transcript_html(truth, hyp):
    ws, status, mapping = scoring.word_status(truth["turns"], hyp)
    out = []
    for w, s in zip(ws, status):
        spk = mapping.get(w["speaker"], "?")
        style = {"ok": f"color:{COL.get(spk, GREY)}", "wrong_speaker": f"color:{BAD};font-weight:700;text-decoration:underline",
                 "unsure": "color:#9e9e9e;font-style:italic", "recognition_error": "color:#bdbdbd"}[s]
        out.append(f'<span title="{spk}" style="{style}">{html.escape(w["word"])}</span>')
    return " ".join(out)
