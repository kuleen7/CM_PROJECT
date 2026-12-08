"""FLEURS loader (Kannada kn_in, Hindi hi_in, Indian-English-free en_us) + pseudo-speaker inference.

FLEURS has transcripts, gender, and one recording channel per speaker, but NO speaker id. We infer
pseudo-speakers by clustering ECAPA embeddings within gender. This is documented as a limitation: it only
needs to guarantee that two roles in one mix never share a real voice, and that a role keeps one voice."""
from __future__ import annotations

import csv
import numpy as np
import pandas as pd
import soundfile as sf

from .config import FLEURS, LANGS, CACHE, SR
from .text import normalize


def load_split(lang: str, split: str) -> pd.DataFrame:
    folder = FLEURS / LANGS[lang]
    rows = []
    with open(folder / f"{split}.tsv", encoding="utf8", newline="") as f:
        for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(r) < 7:
                continue
            sid, fn, raw, norm, _chars, n, gender = r[:7]
            rows.append(dict(lang=lang, split=split, sent_id=int(sid), file=fn, raw=raw,
                             text=normalize(norm or raw), n_samples=int(n), gender=gender.strip().lower()))
    df = pd.DataFrame(rows)
    df["path"] = [str(folder / split / split / f) for f in df.file]
    df["dur"] = df.n_samples / SR
    df["uid"] = [f"{lang}_{split}_{f[:-4]}" for f in df.file]
    df["tokens"] = [t.split() for t in df.text]
    return df[df.tokens.map(len) >= 4].reset_index(drop=True)


def read_wav(path, sr=SR):
    x, s = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(1)
    if s != sr:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(int(s), sr)
        x = resample_poly(x, sr // g, int(s) // g).astype(np.float32)
    return x


def utterance_embeddings(df: pd.DataFrame, tag: str) -> np.ndarray:
    from . import speakers
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"emb_{tag}.npy"
    if f.exists():
        e = np.load(f)
        if len(e) == len(df):
            return e
    from tqdm import tqdm
    e = np.stack([speakers.embed(read_wav(p)[: 10 * SR]) for p in tqdm(df.path, desc=f"embed {tag}")])
    np.save(f, e)
    return e


def with_pseudo_speakers(lang: str, split: str, thr: float = 0.45, min_utts: int = 6, core: float = 0.85):
    """Returns (df, emb): df has column 'voice' (pseudo-speaker id) and 'emb_i' (row into emb). Average-linkage clustering on cosine distance within gender."""
    from sklearn.cluster import AgglomerativeClustering
    df = load_split(lang, split)
    emb = utterance_embeddings(df, f"{lang}_{split}")
    df["emb_i"] = np.arange(len(df))
    voice = np.array([""] * len(df), dtype=object)
    for g in sorted(df.gender.unique()):
        idx = np.where(df.gender.values == g)[0]
        if len(idx) < 2:
            continue
        lab = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                      distance_threshold=thr).fit_predict(emb[idx])
        for i, l in zip(idx, lab):
            voice[i] = f"{lang}_{split}_{g[0]}{l}"
    df["voice"] = voice
    # keep each voice's core utterances (closest `core` fraction to its centroid) to drop outliers / merge errors
    keep_rows = []
    for v, g in df[df.voice != ""].groupby("voice"):
        c = emb[g.emb_i.values].mean(0); c /= np.linalg.norm(c) + 1e-9
        d = 1 - emb[g.emb_i.values] @ c
        keep_rows += list(g.index[d <= np.quantile(d, core)])
    df = df.loc[keep_rows]
    counts = df.voice.value_counts()
    df = df[df.voice.isin(counts[counts >= min_utts].index)].reset_index(drop=True)
    return df, emb


def voice_centroids(df, emb):
    out = {}
    for v, g in df.groupby("voice"):
        c = emb[g.emb_i.values].mean(0)
        out[v] = c / (np.linalg.norm(c) + 1e-9)
    return out
