"""Who talks when: a small Markov model of an OPD consultation (doctor leads; patient answers; a relative cuts in),
with controllable overlap. Output is a list of turns with exact start/end times."""
from __future__ import annotations

import numpy as np

ROLES = {2: ["doctor", "patient"], 3: ["doctor", "patient", "relative"]}

# P(next speaker | current speaker)
TRANS = {
    "doctor":   {"patient": 0.62, "relative": 0.38},
    "patient":  {"doctor": 0.62, "relative": 0.38},
    "relative": {"doctor": 0.50, "patient": 0.50},
}


def speaker_sequence(n_spk, n_turns, rng):
    roles = ROLES[n_spk]
    seq = ["doctor"]
    while len(seq) < n_turns:
        opts = {r: p for r, p in TRANS[seq[-1]].items() if r in roles}
        z = sum(opts.values())
        seq.append(str(rng.choice(list(opts), p=[p / z for p in opts.values()])))
    return seq


def timeline(durs, seq, overlap_prob, rng, head=0.5, gap=(0.25, 1.2), ov=(1.0, 4.0)):
    """Returns [(start, end)] and the overlapped-seconds total."""
    spans, t_end = [], head
    for i, d in enumerate(durs):
        if i == 0:
            s = head
        elif rng.random() < overlap_prob:
            o = min(rng.uniform(*ov), 0.5 * min(durs[i - 1], d))
            s = t_end - o
        else:
            s = t_end + rng.uniform(*gap)
        spans.append((s, s + d))
        t_end = s + d
    return spans


def overlap_seconds(spans):
    ev = sorted([(s, 1) for s, _ in spans] + [(e, -1) for _, e in spans])
    cur, last, tot = 0, 0.0, 0.0
    for t, d in ev:
        if cur >= 2:
            tot += t - last
        cur += d
        last = t
    return tot
