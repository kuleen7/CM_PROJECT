"""Who is speaking when. Three splitters share one output format: list of {start,end,speaker,unsure}.

  own      : Silero VAD -> sliding-window ECAPA embeddings -> clustering. Windows whose voice is ambiguous
             (small margin between best and second-best speaker) are flagged `unsure`: this is our
             'overlap-aware front end'.
  pyannote : pyannote/speaker-diarization-3.1 (needs a Hugging Face token + accepted terms).
  oracle   : true turns from the ground truth (upper bound for attribution)."""
from __future__ import annotations

import numpy as np
import torch

from .config import SR
from . import speakers

_VAD = None


def vad_mask(x, hop=0.01):
    """Boolean speech mask at 10 ms resolution."""
    global _VAD
    from silero_vad import load_silero_vad, get_speech_timestamps
    if _VAD is None:
        _VAD = load_silero_vad()
    ts = get_speech_timestamps(torch.from_numpy(x), _VAD, sampling_rate=SR, return_seconds=True,
                               min_silence_duration_ms=150, min_speech_duration_ms=150)
    m = np.zeros(int(len(x) / SR / hop) + 1, bool)
    for t in ts:
        m[int(t["start"] / hop): int(t["end"] / hop)] = True
    return m


def window_embeddings(x, win=2.0, hop=0.5, min_speech=0.6):
    """Stage 1 (expensive, cacheable): VAD mask + ECAPA embedding of every window that is mostly speech."""
    m = vad_mask(x)
    dur = len(x) / SR
    starts = np.arange(0, max(dur - win, 0) + 1e-6, hop)
    keep, wins = [], []
    for i, t in enumerate(starts):
        a, b = int(t * 100), int((t + win) * 100)
        frac = m[a:b].mean() if b > a else 0
        if frac >= min_speech:
            keep.append(i)
            wins.append(x[int(t * SR): int((t + win) * SR)])
    E = (np.concatenate([speakers.embed_many(wins[i:i + 64]) for i in range(0, len(wins), 64)])
         if wins else np.zeros((0, 192), np.float32))
    return {"mask": m, "starts": starts, "keep": keep, "E": E, "win": win, "hop": hop, "dur": dur}


def _viterbi(S, penalty):
    """Most likely speaker path over windows: maximise sum of similarities minus a penalty per speaker switch."""
    T, K = S.shape
    if penalty <= 0 or T < 2 or K < 2:
        return S.argmax(1)
    score = S[0].copy(); back = np.zeros((T, K), int)
    for t in range(1, T):
        stay = score
        sw = score.max() - penalty
        best_prev = np.where(stay >= sw, np.arange(K), score.argmax())
        score = np.maximum(stay, sw) + S[t]
        back[t] = best_prev
    path = np.zeros(T, int); path[-1] = score.argmax()
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t][path[t]]
    return path


def diarize_from_embeddings(w, n_spk=None, thr=0.6, margin=0.12, penalty=0.0):
    """Stage 2 (cheap): cluster windows, smooth, flag ambiguous windows, paint a 10 ms grid, emit segments."""
    from sklearn.cluster import AgglomerativeClustering
    m, E, keep, starts, win, hop, dur = w["mask"], w["E"], w["keep"], w["starts"], w["win"], w["hop"], w["dur"]
    if len(E) < 2:
        return [{"start": 0.0, "end": dur, "speaker": "S0", "unsure": False}] if m.any() else []
    cl = AgglomerativeClustering(n_clusters=n_spk, metric="cosine", linkage="average",
                                 distance_threshold=None if n_spk else thr)
    lab = cl.fit_predict(E)
    ks = sorted(set(lab))
    C = np.stack([E[lab == k].mean(0) for k in ks])
    C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9
    S = E @ C.T
    best = _viterbi(S, penalty)
    srt = np.sort(S, 1)
    marg = (srt[:, -1] - srt[:, -2]) if S.shape[1] > 1 else np.ones(len(S))
    unsure = marg < margin
    nfr = len(m)
    lab_grid = np.full(nfr, -1, int); uns_grid = np.zeros(nfr, bool)
    for wi, i in enumerate(keep):
        a = int((starts[i] + (win - hop) / 2) * 100); b = int((starts[i] + (win + hop) / 2) * 100)
        lab_grid[a:b] = best[wi]; uns_grid[a:b] = unsure[wi]
    idx = np.where(lab_grid >= 0)[0]
    for f in np.where(m & (lab_grid < 0))[0]:
        j = idx[np.abs(idx - f).argmin()]
        lab_grid[f], uns_grid[f] = lab_grid[j], uns_grid[j]
    segs, cur = [], None
    for f in range(nfr):
        key = (int(lab_grid[f]), bool(uns_grid[f])) if (m[f] and lab_grid[f] >= 0) else None
        if key != cur:
            if cur is not None:
                segs.append({"start": s / 100, "end": f / 100, "speaker": f"S{cur[0]}", "unsure": cur[1]})
            cur, s = key, f
    if cur is not None:
        segs.append({"start": s / 100, "end": nfr / 100, "speaker": f"S{cur[0]}", "unsure": cur[1]})
    return [g for g in segs if g["end"] - g["start"] >= 0.1]


# frozen defaults (chosen on DEV only, see PREREG.md)
OWN_PARAMS = dict(win=2.0, hop=0.5, min_speech=0.6, thr=0.6, margin=0.12, penalty=0.5)


def own_diarize(x, n_spk=None, **kw):
    p = {**OWN_PARAMS, **kw}
    w = window_embeddings(x, p["win"], p["hop"], p["min_speech"])
    return diarize_from_embeddings(w, n_spk, p["thr"], p["margin"], p["penalty"])


_PYA = None


def pyannote_diarize(path, n_spk=None, token=None):
    global _PYA
    if _PYA is None:
        import os
        from pyannote.audio import Pipeline
        token = token or os.environ.get("HF_TOKEN")
        try:                      # pyannote.audio >= 4 uses `token`, older versions `use_auth_token`
            _PYA = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=token)
        except TypeError:
            _PYA = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=token)
        if torch.cuda.is_available():
            _PYA.to(torch.device("cuda"))
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32")
    d = _PYA({"waveform": torch.from_numpy(x)[None], "sample_rate": sr}, num_speakers=n_spk)
    d = getattr(d, "speaker_diarization", d)      # v4 returns an object wrapping the Annotation
    return [{"start": float(t.start), "end": float(t.end), "speaker": str(s), "unsure": False}
            for t, _, s in d.itertracks(yield_label=True)]


def oracle_diarize(truth):
    return [{"start": t["start"], "end": t["end"], "speaker": t["speaker"], "unsure": False} for t in truth["turns"]]


def flag_overlaps(segs):
    """Mark every segment portion where two different speakers are active as unsure (used for pyannote)."""
    out = []
    for i, a in enumerate(segs):
        cuts = {a["start"], a["end"]}
        for j, b in enumerate(segs):
            if i != j and b["speaker"] != a["speaker"] and b["start"] < a["end"] and b["end"] > a["start"]:
                cuts |= {max(a["start"], b["start"]), min(a["end"], b["end"])}
        cuts = sorted(cuts)
        for s, e in zip(cuts[:-1], cuts[1:]):
            mid = (s + e) / 2
            ov = any(b["speaker"] != a["speaker"] and b["start"] <= mid < b["end"] for b in segs)
            out.append({"start": s, "end": e, "speaker": a["speaker"], "unsure": a["unsure"] or ov})
    return sorted(out, key=lambda g: g["start"])
