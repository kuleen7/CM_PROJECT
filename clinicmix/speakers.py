"""Speaker embeddings (SpeechBrain ECAPA-TDNN, open, no token needed). Used for (a) inferring pseudo-speaker
identities in FLEURS (which ships no speaker ids), (b) our own splitter, (c) the channel-vs-voice check."""
from __future__ import annotations

import numpy as np
import torch

from .config import SR, CACHE

_MODEL = None


def _device():
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def get_model():
    global _MODEL
    if _MODEL is None:
        from speechbrain.inference.speaker import EncoderClassifier
        try:
            from speechbrain.utils.fetching import LocalStrategy
            kw = {"local_strategy": LocalStrategy.COPY}
        except Exception:
            kw = {}
        _MODEL = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(CACHE / "ecapa"),
            run_opts={"device": _device()}, **kw)
    return _MODEL


@torch.no_grad()
def embed(wav: np.ndarray) -> np.ndarray:
    """wav: float32 mono 16 kHz. Returns L2-normalised 192-d vector."""
    m = get_model()
    x = torch.from_numpy(np.asarray(wav, dtype=np.float32))[None].to(_device())
    e = m.encode_batch(x).squeeze().float().cpu().numpy()
    return e / (np.linalg.norm(e) + 1e-9)


@torch.no_grad()
def embed_many(wavs):
    """Pad-and-batch for equal-ish windows."""
    m = get_model()
    L = max(len(w) for w in wavs)
    x = np.zeros((len(wavs), L), np.float32)
    lens = np.array([len(w) / L for w in wavs], np.float32)
    for i, w in enumerate(wavs):
        x[i, :len(w)] = w
    e = m.encode_batch(torch.from_numpy(x).to(_device()), torch.from_numpy(lens).to(_device()))
    e = e.squeeze(1).float().cpu().numpy()
    return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
