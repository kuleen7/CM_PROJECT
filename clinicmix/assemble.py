"""Speaker-first cascade: group diarization segments into speaker chunks, transcribe each chunk, and label its
words with the chunk's speaker. A chunk is `unsure` if the splitter flagged it (overlap / ambiguous voice)."""
from __future__ import annotations

import numpy as np

from .config import SR


def merge_segments(segs, max_gap=0.6, max_len=25.0, min_len=0.3):
    """Merge neighbouring segments of the same speaker and flag; split anything longer than max_len."""
    out = []
    for g in sorted(segs, key=lambda g: (g["start"], g["end"])):
        if out and out[-1]["speaker"] == g["speaker"] and out[-1]["unsure"] == g["unsure"] \
                and g["start"] - out[-1]["end"] <= max_gap and g["end"] - out[-1]["start"] <= max_len:
            out[-1]["end"] = max(out[-1]["end"], g["end"])
        else:
            out.append(dict(g))
    res = []
    for g in out:
        a = g["start"]
        while g["end"] - a > max_len:
            res.append({**g, "start": a, "end": a + max_len}); a += max_len
        if g["end"] - a >= min_len:
            res.append({**g, "start": a})
    return res


def transcribe_segments(x, segs, lang, transcriber, tag, pad=0.12, unsure_policy="flag"):
    """Return time-ordered words: [{word,start,speaker,unsure}] (times interpolated inside each chunk)."""
    words = []
    for ci, g in enumerate(merge_segments(segs)):
        a, b = max(0.0, g["start"] - pad), min(len(x) / SR, g["end"] + pad)
        text = transcriber(x[int(a * SR): int(b * SR)], lang, tag, g["start"], g["end"])
        toks = text.split()
        for i, w in enumerate(toks):
            t = g["start"] + (g["end"] - g["start"]) * (i / max(len(toks), 1))
            words.append({"word": w, "start": t, "order": ci * 10000 + i, "speaker": g["speaker"], "unsure": bool(g["unsure"])})
    return words
