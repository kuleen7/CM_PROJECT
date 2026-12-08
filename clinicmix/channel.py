"""Room and recording-channel simulation. ONE room and ONE phone channel per mix, shared by all speakers,
so a model cannot tell speakers apart by recording channel (the shortcut ClinicMix is built to remove)."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve

from .config import SR

PROFILES = {
    "clean": None,
    "phone_wide": dict(lo=100, hi=7000, mulaw=True, drive=1.0),
    "phone_narrow": dict(lo=300, hi=3400, mulaw=True, drive=1.5),
}


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)) + 1e-12))


def active_rms(x, sr=SR, frame=0.032, floor_db=-45.0):
    """RMS over frames that are not silent (so quiet gaps do not inflate level estimates)."""
    n = int(frame * sr)
    if len(x) < n:
        return rms(x)
    fr = x[: len(x) // n * n].reshape(-1, n)
    e = np.sqrt((fr ** 2).mean(1) + 1e-12)
    thr = e.max() * 10 ** (floor_db / 20)
    sel = e > thr
    return float(np.sqrt((fr[sel] ** 2).mean() + 1e-12)) if sel.any() else rms(x)


def trim_silence(x, sr=SR, top_db=35, pad=0.08):
    n = int(0.02 * sr)
    if len(x) < 4 * n:
        return x
    fr = x[: len(x) // n * n].reshape(-1, n)
    e = 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9)
    on = np.where(e > e.max() - top_db)[0]
    a = max(0, on[0] * n - int(pad * sr))
    b = min(len(x), (on[-1] + 1) * n + int(pad * sr))
    return x[a:b]


def synthetic_rir(rt60: float, rng, sr=SR, drr_db=6.0):
    """Direct path + exponentially decaying noise tail with RT60 = rt60 (seconds). Cheap, controllable, reproducible."""
    n = int(min(max(rt60, 0.05) * 1.2, 1.0) * sr)
    t = np.arange(n) / sr
    tail = rng.standard_normal(n) * np.exp(-6.9078 * t / max(rt60, 1e-3))
    tail[: int(0.004 * sr)] = 0
    tail_e = np.sum(tail ** 2)
    rir = np.zeros(n)
    d = int(rng.uniform(0.002, 0.008) * sr)
    rir[d] = 1.0
    rir += tail * np.sqrt(10 ** (-drr_db / 10) / (tail_e + 1e-12))
    return rir.astype(np.float32)


def apply_rir(x, rir):
    return fftconvolve(x, rir)[: len(x)].astype(np.float32)


def phone_channel(x, profile: str, rng, sr=SR):
    p = PROFILES[profile]
    if p is None:
        return x
    sos = butter(4, [p["lo"], min(p["hi"], sr / 2 - 100)], btype="band", fs=sr, output="sos")
    y = sosfilt(sos, x).astype(np.float32)
    pk = np.max(np.abs(y)) + 1e-9
    y = y / pk
    y = np.tanh(p["drive"] * y) / np.tanh(p["drive"])       # mild AGC / clipping
    if p["mulaw"]:
        mu = 255.0
        c = np.sign(y) * np.log1p(mu * np.abs(y)) / np.log1p(mu)
        c = np.round((c + 1) / 2 * 255) / 255 * 2 - 1       # 8-bit
        y = np.sign(c) * (1 / mu) * ((1 + mu) ** np.abs(c) - 1)
    return (y * pk).astype(np.float32)


def find_pauses(x, sr=SR, min_dur=0.1, thr_db=-22.0, frame=0.02):
    """Within-utterance low-energy gaps (between-word pauses) as [(start_s, end_s)] relative to the clip."""
    n = int(frame * sr)
    if len(x) < 4 * n:
        return []
    fr = x[: len(x) // n * n].reshape(-1, n)
    e = np.sqrt((fr ** 2).mean(1) + 1e-12)
    low = e < active_rms(x) * 10 ** (thr_db / 20)
    out, a = [], None
    for i, v in enumerate(np.append(low, False)):
        if v and a is None:
            a = i
        elif not v and a is not None:
            if (i - a) * frame >= min_dur:
                out.append((a * frame, i * frame))
            a = None
    return out
