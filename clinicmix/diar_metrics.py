"""Frame-level speaker metrics (cheap, no ASR). 10 ms frames.
   confusion  : among frames with ONE true speaker and a hypothesised speaker, share filed under the wrong speaker
                (after the best speaker matching). This is the 'who said it' error before any ASR noise.
   missed     : true speech frames with no hypothesis
   unsure     : share of hyp frames flagged unsure, and how many true-overlap frames those flags catch"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def _grid(turns, key, dur, roles):
    T = int(dur * 100) + 1
    G = np.zeros((len(roles), T), bool)
    for t in turns:
        G[roles.index(t[key]), int(t["start"] * 100): int(t["end"] * 100)] = True
    return G


def frame_metrics(truth, segs):
    roles = sorted({t["speaker"] for t in truth["turns"]})
    dur = max(truth["duration"], max((g["end"] for g in segs), default=0)) + 0.1
    R = _grid(truth["turns"], "speaker", dur, roles)
    hs = sorted({g["speaker"] for g in segs}) or ["S0"]
    T = R.shape[1]
    H = np.zeros((len(hs), T), bool); U = np.zeros(T, bool)
    for g in segs:
        a, b = int(g["start"] * 100), int(g["end"] * 100)
        H[hs.index(g["speaker"]), a:b] = True
        if g["unsure"]:
            U[a:b] = True
    n_true = R.sum(0)
    single = (n_true == 1) & H.any(0)
    C = np.zeros((len(roles), len(hs)))
    for i in range(len(roles)):
        for j in range(len(hs)):
            C[i, j] = (R[i] & H[j] & single).sum()
    ri, ci = linear_sum_assignment(-C)
    ok = C[ri, ci].sum()
    tot = max(single.sum(), 1)
    overlap = n_true >= 2
    return {"confusion": 1 - ok / tot, "missed": ((n_true >= 1) & ~H.any(0)).sum() / max((n_true >= 1).sum(), 1),
            "unsure_share": U.sum() / max(H.any(0).sum(), 1),
            "overlap_flagged": (U & overlap).sum() / max(overlap.sum(), 1), "n_hyp_spk": len(hs), "frames": int(tot)}
