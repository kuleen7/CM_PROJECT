"""Noise cleaning. Methods: none | noisereduce (spectral gating, CPU) | sepformer (SpeechBrain DNS4, GPU)."""
from __future__ import annotations

import numpy as np
import soundfile as sf
import torch

from .config import SR, CACHE

_SEP = None


def _sepformer():
    global _SEP
    if _SEP is None:
        from speechbrain.inference.separation import SepformerSeparation
        try:
            from speechbrain.utils.fetching import LocalStrategy
            kw = {"local_strategy": LocalStrategy.COPY}
        except Exception:
            kw = {}
        _SEP = SepformerSeparation.from_hparams(
            source="speechbrain/sepformer-dns4-16k-enhancement", savedir=str(CACHE / "sepformer"),
            run_opts={"device": "cuda:0" if torch.cuda.is_available() else "cpu"}, **kw)
    return _SEP


@torch.no_grad()
def _sep_enhance(x, chunk=6.0, xfade=0.5):
    m = _sepformer()
    dev = next(m.mods.parameters()).device
    n, c, f = len(x), int(chunk * SR), int(xfade * SR)
    out = np.zeros(n, np.float32)
    wsum = np.zeros(n, np.float32)
    step = c - f
    for a in range(0, max(n - f, 1), step):
        seg = x[a:a + c]
        y = m.separate_batch(torch.from_numpy(seg)[None].to(dev))[0, :, 0].float().cpu().numpy()
        w = np.ones(len(y), np.float32)
        if a > 0:
            w[:f] = np.linspace(0, 1, f)[: len(y)]
        if a + c < n:
            w[-f:] = np.minimum(w[-f:], np.linspace(1, 0, f))
        out[a:a + len(y)] += y * w
        wsum[a:a + len(y)] += w
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    out = out / np.maximum(wsum, 1e-6)
    # keep the original level (the enhancer rescales)
    return (out * (np.sqrt((x ** 2).mean() + 1e-12) / np.sqrt((out ** 2).mean() + 1e-12))).astype(np.float32)


def enhance(x: np.ndarray, method: str) -> np.ndarray:
    if method in (None, "none", "raw"):
        return x
    if method == "noisereduce":
        import noisereduce as nr
        return nr.reduce_noise(y=x, sr=SR, stationary=False, prop_decrease=0.9).astype(np.float32)
    if method == "sepformer":
        return _sep_enhance(x)
    raise ValueError(method)


def enhanced_path(wav_path, mix_id: str, method: str):
    """Cached enhanced audio on disk."""
    out = CACHE / "enh" / method / f"{mix_id}.wav"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        x, _ = sf.read(wav_path, dtype="float32")
        sf.write(out, enhance(x, method), SR, subtype="PCM_16")
    return out
