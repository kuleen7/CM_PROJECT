"""Speaker-attributed scoring.

cpWER (concatenated minimum-permutation WER): join each speaker's words, try all ways of matching
hypothesis speakers to reference speakers, take the cheapest. Right words under the wrong speaker
count as errors, which plain WER does not see.

We also report:
  * pooled WER  - speaker labels ignored, everything in time order (recognition quality only)
  * attribution error - among words recognised correctly, the share filed under the wrong speaker
  * coverage - share of hypothesis words the system committed to (not flagged "unsure")
"""
from __future__ import annotations

import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.optimize import linear_sum_assignment


def edit_distance(a, b) -> int:
    return int(Levenshtein.distance(list(a), list(b)))


def cp_errors(ref: dict, hyp: dict):
    """ref/hyp: {speaker: [tokens]}. Returns (errors, n_ref_tokens, mapping hyp_spk->ref_spk)."""
    rs, hs = list(ref), list(hyp)
    n = max(len(rs), len(hs), 1)
    cost = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        for j in range(n):
            r = ref[rs[i]] if i < len(rs) else []
            h = hyp[hs[j]] if j < len(hs) else []
            cost[i, j] = edit_distance(r, h)
    ri, ci = linear_sum_assignment(cost)
    errors = int(cost[ri, ci].sum())
    n_ref = sum(len(v) for v in ref.values())
    mapping = {hs[j]: rs[i] for i, j in zip(ri, ci) if i < len(rs) and j < len(hs)}
    return errors, n_ref, mapping


def pooled_errors(ref_words, hyp_words):
    return edit_distance(ref_words, hyp_words), len(ref_words)


def attribution_stats(ref_tagged, hyp_tagged, mapping):
    """ref_tagged: [(word, speaker)] in time order; hyp_tagged: [(word, speaker|None, unsure)] in time order.
    Align pooled streams, then among exactly-matched words count wrong-speaker ones."""
    rw = [w for w, _ in ref_tagged]
    hw = [t[0] for t in hyp_tagged]
    ops = Levenshtein.opcodes(rw, hw)
    matched = wrong = unsure = 0
    for tag, i1, i2, j1, j2 in ops:
        if tag != "equal":
            continue
        for k in range(i2 - i1):
            _, true_spk = ref_tagged[i1 + k]
            _, hyp_spk, is_unsure = hyp_tagged[j1 + k]
            matched += 1
            if is_unsure:
                unsure += 1
                continue
            if mapping.get(hyp_spk) != true_spk:
                wrong += 1
    committed = matched - unsure
    return {"matched": matched, "committed": committed, "unsure": unsure, "wrong": wrong}


def _order(w):
    """Chunk-then-word order when available (so overlapping chunks are not interleaved), else time."""
    return w.get("order", w["start"])


def score_recording(truth_turns, hyp_words, unit="word"):
    """truth_turns: [{speaker, start, text_tokens}] ; hyp_words: [{word, start, speaker, unsure}].
    Returns dict of counts (so corpora can be summed or bootstrapped)."""
    ref = {}
    ref_tagged = []
    for t in sorted(truth_turns, key=lambda t: t["start"]):
        ref.setdefault(t["speaker"], []).extend(t["tokens"])
        ref_tagged.extend((w, t["speaker"]) for w in t["tokens"])
    hyp = {}
    hyp_sorted = sorted(hyp_words, key=_order)
    for w in hyp_sorted:
        hyp.setdefault(w["speaker"], []).append(w["word"])
    cp_err, n_ref, mapping = cp_errors(ref, hyp)
    pooled_err, _ = pooled_errors([w for w, _ in ref_tagged], [w["word"] for w in hyp_sorted])
    att = attribution_stats(ref_tagged, [(w["word"], w["speaker"], w.get("unsure", False)) for w in hyp_sorted], mapping)
    return {
        "n_ref": n_ref, "n_hyp": len(hyp_sorted),
        "cp_err": cp_err, "pooled_err": pooled_err,
        "n_spk_ref": len(ref), "n_spk_hyp": len(hyp),
        **{f"att_{k}": v for k, v in att.items()},
    }


def rates(rows):
    """Aggregate a list of score_recording dicts into corpus-level rates."""
    s = lambda k: sum(r[k] for r in rows)
    n = max(s("n_ref"), 1)
    out = {"cpWER": s("cp_err") / n, "WER": s("pooled_err") / n}
    out["attribution_penalty"] = out["cpWER"] - out["WER"]
    m = s("att_matched")
    out["wrong_speaker_rate"] = s("att_wrong") / max(s("att_committed"), 1)
    out["coverage"] = s("att_committed") / max(m, 1)
    return out


def word_status(truth_turns, hyp_words):
    """Per hypothesis word (time order): 'ok' | 'wrong_speaker' | 'unsure' | 'recognition_error', plus the speaker mapping."""
    ref = {}
    ref_tagged = []
    for t in sorted(truth_turns, key=lambda t: t["start"]):
        ref.setdefault(t["speaker"], []).extend(t["tokens"])
        ref_tagged.extend((w, t["speaker"]) for w in t["tokens"])
    ws = sorted(hyp_words, key=_order)
    hyp = {}
    for w in ws:
        hyp.setdefault(w["speaker"], []).append(w["word"])
    _, _, mapping = cp_errors(ref, hyp)
    status = ["recognition_error"] * len(ws)
    for tag, i1, i2, j1, j2 in Levenshtein.opcodes([w for w, _ in ref_tagged], [w["word"] for w in ws]):
        if tag == "equal":
            for k in range(i2 - i1):
                w = ws[j1 + k]
                status[j1 + k] = "unsure" if w.get("unsure") else ("ok" if mapping.get(w["speaker"]) == ref_tagged[i1 + k][1] else "wrong_speaker")
    return ws, status, mapping
