"""Clinically meaningful wrong-speaker errors.

For role-plays, annotators list the safety-critical statements (allergy, dose, symptom, medicine ...) with who
REALLY said them. We then look at what the system wrote for that stretch and under which speaker.

critical.csv columns: id,speaker,phrase,why     (id = recording id; phrase = the key words as spoken, normalised)
Outcome per statement: CORRECT (found, right speaker) | WRONG-SPEAKER (found, wrong speaker: the dangerous case)
                       | UNSURE (found, flagged unsure) | MISSED (not recognised)"""
from __future__ import annotations

import csv
from rapidfuzz import fuzz

from .text import normalize
from .scoring import cp_errors


def classify(truth_turns, hyp_words, statements, thresh=70):
    ref = {}
    for t in sorted(truth_turns, key=lambda t: t["start"]):
        ref.setdefault(t["speaker"], []).extend(t["tokens"])
    hyp = {}
    for w in sorted(hyp_words, key=lambda w: w["start"]):
        hyp.setdefault(w["speaker"], []).append(w["word"])
    _, _, mapping = cp_errors(ref, hyp)
    ws = sorted(hyp_words, key=lambda w: w["start"])
    out = []
    for st in statements:
        ph = normalize(st["phrase"]).split()
        n = len(ph)
        best, best_i = 0, None
        for i in range(max(len(ws) - n + 1, 1)):
            cand = " ".join(w["word"] for w in ws[i:i + n])
            s = fuzz.ratio(cand, " ".join(ph))
            if s > best:
                best, best_i = s, i
        if best_i is None or best < thresh:
            out.append({**st, "outcome": "MISSED", "score": best}); continue
        win = ws[best_i:best_i + n]
        spk = max({w["speaker"] for w in win}, key=[w["speaker"] for w in win].count)
        if all(w["unsure"] for w in win):
            oc = "UNSURE"
        else:
            oc = "CORRECT" if mapping.get(spk) == st["speaker"] else "WRONG-SPEAKER"
        out.append({**st, "outcome": oc, "score": best, "system_speaker": spk})
    return out


def load_statements(path):
    rows = {}
    for r in csv.DictReader(open(path, encoding="utf8")):
        rows.setdefault(r["id"], []).append(r)
    return rows
