"""The two 'no cheating' checks that make ClinicMix trustworthy.

(a) SILENCE PROBE. Between-word pauses contain no speech, only whatever the recording channel leaves behind. If
    the pauses of different speakers in one mix can be told apart, a model could attribute words by listening
    to *silence*. We measure leave-one-out nearest-neighbour accuracy of pauses -> speaker, against a label-shuffle
    chance level. Naive mixing (each clip keeps its own channel) should leak; ClinicMix's shared room + noise + phone
    channel should sit near chance.

(b) ONE VOICE, TWO CHANNELS. A good speaker splitter follows the voice, not the channel. For anchor clip A (voice v,
    channel 1) we compare similarity to the same voice on channel 2 versus a different voice on channel 1.
    Accuracy near 100% = voice-driven, near 50% = coin flip, below 50% = channel-driven (the shortcut)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from .config import SR


# ---------------------------------------------------------------- (a) silence probe
def _logmel_mean(seg, n_mels=40):
    import torch, torchaudio
    mel = torchaudio.transforms.MelSpectrogram(SR, n_fft=512, hop_length=160, n_mels=n_mels)(torch.from_numpy(seg))
    return torch.log(mel + 1e-8).mean(1).numpy()


def silence_probe(mix_dir: Path, max_mixes=None, min_pause=0.12, seed=0):
    rng = np.random.default_rng(seed)
    accs, chances, n_used = [], [], 0
    files = sorted((Path(mix_dir) / "truth").glob("*.json"))[:max_mixes]
    for f in files:
        t = json.loads(f.read_text(encoding="utf8"))
        x, _ = sf.read(Path(mix_dir) / "audio" / f"{t['id']}.wav", dtype="float32")
        feats, labels = [], []
        for i, turn in enumerate(t["turns"]):
            others = [(o["start"], o["end"]) for j, o in enumerate(t["turns"]) if j != i]
            for a, b in turn["pauses"]:
                if b - a < min_pause or any(min(b, oe) > max(a, os_) for os_, oe in others):
                    continue                      # keep only pauses where nobody else is talking
                seg = x[int(a * SR): int(b * SR)]
                if len(seg) >= 1600:
                    feats.append(_logmel_mean(seg)); labels.append(turn["speaker"])
        labels = np.array(labels)
        if len(set(labels)) < 2 or len(labels) < 8:
            continue
        F = np.stack(feats)
        F = (F - F.mean(0)) / (F.std(0) + 1e-6)
        D = ((F[:, None] - F[None]) ** 2).sum(-1)
        np.fill_diagonal(D, np.inf)
        nn = D.argmin(1)
        accs.append(float((labels[nn] == labels).mean()))
        ch = []
        for _ in range(50):
            sh = rng.permutation(labels)
            ch.append((sh[nn] == sh).mean())
        chances.append(float(np.mean(ch)))
        n_used += 1
    return {"mixes_used": n_used, "nn_accuracy": float(np.mean(accs)) if accs else None,
            "chance": float(np.mean(chances)) if chances else None,
            "excess_over_chance": float(np.mean(accs) - np.mean(chances)) if accs else None}


# ---------------------------------------------------------------- (b) one voice, two channels
def one_voice_two_channels(pool, n_anchors=60, clip_s=4.0, seed=0, embed_fn=None):
    """pool: DataFrame from corpus.with_pseudo_speakers. Returns triplet accuracy and mean cosines."""
    from . import channel, noise
    from .corpus import read_wav
    from . import speakers
    embed_fn = embed_fn or speakers.embed
    rng = np.random.default_rng(seed)
    babble_paths = list(pool.path.sample(min(60, len(pool)), random_state=seed))

    def render(x, profile, rt60, kind, snr):
        n = len(x)
        y = channel.apply_rir(x, channel.synthetic_rir(rt60, rng))
        bed, _ = noise.make_noise_bed(n, rng, babble_paths, kind=kind)
        y, _ = noise.add_at_snr(y, bed, snr)
        return channel.phone_channel(y, profile, rng)

    voices = [v for v, c in pool.voice.value_counts().items() if c >= 2]
    wins = 0; sims_same = []; sims_diff = []
    for _ in range(n_anchors):
        v, v2 = rng.choice(voices, 2, replace=False)
        a = pool[pool.voice == v].sample(2, random_state=int(rng.integers(1 << 30)))
        neg = pool[pool.voice == v2].sample(1, random_state=int(rng.integers(1 << 30))).iloc[0]
        def clip(p):
            x = channel.trim_silence(read_wav(p)); x = x[: int(clip_s * SR)]
            return x / (channel.active_rms(x) + 1e-9) * 0.06
        xa, xp, xn = clip(a.iloc[0].path), clip(a.iloc[1].path), clip(neg.path)
        ch1 = ("phone_narrow", 0.2, "babble", 10.0)
        ch2 = ("phone_wide", 0.6, "fan", 5.0)
        ea = embed_fn(render(xa, *ch1)); ep = embed_fn(render(xp, *ch2)); en = embed_fn(render(xn, *ch1))
        s_pos, s_neg = float(ea @ ep), float(ea @ en)
        sims_same.append(s_pos); sims_diff.append(s_neg)
        wins += s_pos > s_neg
    return {"n": n_anchors, "triplet_accuracy": wins / n_anchors,
            "mean_cos_same_voice_diff_channel": float(np.mean(sims_same)),
            "mean_cos_diff_voice_same_channel": float(np.mean(sims_diff))}
