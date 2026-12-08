"""Background noise beds: babble (a waiting room full of other voices), environmental clips (ESC-50 when
available), and stationary hum/fan/pink noise. One noise bed per mix."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

from .config import SR, DATA
from .channel import active_rms

ESC_CLASSES = ["vacuum_cleaner", "clock_tick", "keyboard_typing", "door_wood_knock", "mouse_click",
               "footsteps", "coughing", "crying_baby", "siren", "car_horn", "engine", "washing_machine",
               "hand_saw", "airplane", "wind", "rain", "clapping", "door_wood_creaks", "sneezing",
               "breathing", "laughing", "snoring", "water_drops"]

_ESC = None


def _esc_index():
    global _ESC
    if _ESC is None:
        _ESC = {}
        root = next((DATA / "esc50").glob("ESC-50-*"), None)
        if root is not None:
            import csv
            with open(root / "meta" / "esc50.csv", newline="") as f:
                for r in csv.DictReader(f):
                    if r["category"] in ESC_CLASSES:
                        _ESC.setdefault(r["category"], []).append(root / "audio" / r["filename"])
    return _ESC


def pink(n, rng):
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.maximum(np.arange(len(X)), 1)
    return np.fft.irfft(X / np.sqrt(f), n).astype(np.float32)


def hum(n, rng, sr=SR, f0=50.0):
    t = np.arange(n) / sr
    x = sum(a * np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6.28)) for k, a in [(1, 1), (2, .5), (3, .3), (4, .15)])
    return (x + 0.05 * rng.standard_normal(n)).astype(np.float32)


def fan(n, rng, sr=SR):
    sos = butter(2, [80, 1500], btype="band", fs=sr, output="sos")
    x = sosfilt(sos, rng.standard_normal(n))
    mod = 1 + 0.2 * np.sin(2 * np.pi * rng.uniform(0.2, 1.0) * np.arange(n) / sr)
    return (x * mod).astype(np.float32)


def loop_to(x, n):
    if len(x) >= n:
        s = int(np.random.default_rng(len(x)).integers(0, len(x) - n + 1))
        return x[s:s + n]
    reps = int(np.ceil(n / len(x)))
    return np.tile(x, reps)[:n]


def env_clip(n, rng, sr=SR):
    idx = _esc_index()
    if not idx:
        return None
    from .corpus import read_wav
    cat = rng.choice(sorted(idx))
    f = idx[cat][int(rng.integers(len(idx[cat])))]
    x = read_wav(str(f), sr)
    return loop_to(x, n), str(cat)


def babble(paths, n, rng, k=5, sr=SR):
    from .corpus import read_wav
    out = np.zeros(n, np.float32)
    for p in rng.choice(paths, size=k, replace=False):
        x = read_wav(p, sr)
        out += loop_to(x, n) * rng.uniform(0.5, 1.0)
    return out


def make_noise_bed(n, rng, babble_paths, kind=None, sr=SR):
    """Returns (noise, description). kind in {babble, env, hum, fan, pink, mixed}."""
    kind = kind or rng.choice(["babble", "env", "fan", "mixed"])
    parts, desc = [], []
    def add(x, name, w=1.0):
        parts.append(w * x / (active_rms(x) + 1e-9)); desc.append(name)
    if kind in ("babble", "mixed"):
        add(babble(babble_paths, n, rng), "babble", 1.0 if kind == "babble" else 0.6)
    if kind in ("env", "mixed"):
        e = env_clip(n, rng)
        if e is not None:
            add(e[0], f"env:{e[1]}", 0.8)
        else:
            add(fan(n, rng), "fan", 0.8)
    if kind == "fan":
        add(fan(n, rng), "fan")
    if kind == "hum":
        add(hum(n, rng), "hum")
    if kind in ("pink", "mixed"):
        add(pink(n, rng), "pink", 0.3)
    bed = np.sum(parts, axis=0).astype(np.float32)
    return bed, "+".join(desc)


def add_at_snr(speech, noise, snr_db):
    """Scale noise so active-speech level / noise level = snr_db (dB)."""
    ps, pn = active_rms(speech), active_rms(noise)
    g = ps / (pn * 10 ** (snr_db / 20) + 1e-12)
    return (speech + g * noise).astype(np.float32), float(g)
