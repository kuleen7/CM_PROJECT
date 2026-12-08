"""ClinicMix generator.

    python -m clinicmix.generate --split dev --name dev_v1 --per-cell 2

Each mix: 2-3 speakers (doctor / patient / relative), one language, real read speech from FLEURS,
ONE shared simulated room, ONE shared noise bed, ONE shared phone-style channel, exact ground truth.
`--naive` skips the shared room/noise/channel (kept only to demonstrate the channel shortcut in the checks)."""
from __future__ import annotations

import argparse
import itertools
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

from . import channel, noise, scenes
from .config import MIXES, SR, LANGS
from .corpus import with_pseudo_speakers, voice_centroids, read_wav


def _seed(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode()) & 0xFFFFFFFF


def generate_mix(pool: pd.DataFrame, cents: dict, lang, n_spk, snr_db, overlap_prob, rng, *, profile="phone_narrow",
                 rt60=None, noise_kind=None, naive=False, n_turns=None, source_floor=False, mix_id="mix"):
    voices = pool.voice.value_counts()
    n_turns = n_turns or int(rng.integers(6, 9))
    need = int(np.ceil(n_turns * 0.7)) + 1
    ok = list(voices[voices >= need].index)
    voices_used = None
    for min_dist in (0.5, 0.4, 0.3, 0.0):          # roles must be clearly different voices; relax only if the pool is tiny
        for _ in range(30):
            cand = list(rng.choice(ok, size=n_spk, replace=False))
            dmin = min(1 - cents[a] @ cents[b] for a, b in itertools.combinations(cand, 2))
            if dmin >= min_dist:
                voices_used = cand; break
        if voices_used:
            break
    roles = scenes.ROLES[n_spk]
    role_voice = dict(zip(roles, voices_used))
    seq = scenes.speaker_sequence(n_spk, n_turns, rng)

    used = {v: set() for v in voices_used}
    turns_src = []
    for role in seq:
        v = role_voice[role]
        cand = pool[(pool.voice == v) & (~pool.uid.isin(used[v])) & (pool.dur < 16)]
        if cand.empty:
            cand = pool[(pool.voice == v) & (~pool.uid.isin(used[v]))]
        row = cand.iloc[int(rng.integers(len(cand)))]
        used[v].add(row.uid)
        turns_src.append((role, row))

    wavs, pauses, gains = [], [], {r: rng.uniform(-3, 3) for r in roles}
    for role, row in turns_src:
        x = channel.trim_silence(read_wav(row.path))
        if source_floor and not naive:
            import noisereduce as nr
            x = nr.reduce_noise(y=x, sr=SR, stationary=True, prop_decrease=0.9).astype(np.float32)
        x = x / (channel.active_rms(x) + 1e-9) * 0.06 * 10 ** (gains[role] / 20)
        wavs.append(x.astype(np.float32))
        pauses.append(channel.find_pauses(wavs[-1]))

    durs = [len(w) / SR for w in wavs]
    spans = scenes.timeline(durs, seq, overlap_prob, rng)
    total = max(e for _, e in spans) + 1.0
    n = int(total * SR)
    mix = np.zeros(n, np.float32)

    rt = rt60 if rt60 is not None else float(rng.uniform(0.15, 0.6))
    room = {r: channel.synthetic_rir(rt, rng, drr_db=float(rng.uniform(2, 9))) for r in roles}
    for (role, row), w, (s, e) in zip(turns_src, wavs, spans):
        y = w if naive else channel.apply_rir(w, room[role])
        a = int(s * SR)
        mix[a:a + len(y)] += y[: n - a]

    noise_desc, profile_used, g = "none", "none", 0.0
    if not naive:
        bed, noise_desc = noise.make_noise_bed(n, rng, babble_paths=list(pool.path.sample(40, random_state=int(rng.integers(1 << 30)))),
                                              kind=noise_kind)
        mix, g = noise.add_at_snr(mix, bed, snr_db)
        mix = channel.phone_channel(mix, profile, rng)
        profile_used = profile
    peak = np.max(np.abs(mix)) + 1e-9
    mix = (mix / peak * 0.9).astype(np.float32)

    truth = {
        "id": mix_id, "lang": lang, "n_speakers": n_spk, "snr_db": snr_db, "overlap_prob": overlap_prob,
        "duration": total, "rt60": rt, "noise": noise_desc, "channel": profile_used, "naive": naive,
        "overlap_ratio": scenes.overlap_seconds(spans) / max(sum(durs), 1e-9),
        "roles": {r: v for r, v in role_voice.items()},
        "voice_dist_min": float(min(1 - cents[a] @ cents[b] for a, b in itertools.combinations(voices_used, 2))) if n_spk > 1 else None,
        "turns": [{"speaker": role, "voice": row.voice, "uid": row.uid, "start": float(s), "end": float(e),
                   "text": row.text, "tokens": list(row.tokens), "gender": row.gender,
                   "pauses": [[float(s + a), float(s + b)] for a, b in ps]}
                  for (role, row), (s, e), ps in zip(turns_src, spans, pauses)],
    }
    return mix, truth


def build(name, split, langs, spks, snrs, per_cell, overlap, naive=False, source_floor=False, profile="phone_narrow", seed=0):
    out = MIXES / name
    (out / "audio").mkdir(parents=True, exist_ok=True)
    (out / "truth").mkdir(exist_ok=True)
    pools, cents = {}, {}
    for lang in langs:
        pools[lang], emb = with_pseudo_speakers(lang, split)
        cents[lang] = voice_centroids(pools[lang], emb)
        print(lang, split, "voices:", pools[lang].voice.nunique(), "utts:", len(pools[lang]))
    rows = []
    cells = list(itertools.product(langs, spks, snrs, overlap))
    for lang, n_spk, snr, ov in tqdm(cells, desc="cells"):
        for k in range(per_cell):
            mid = f"{lang}_s{n_spk}_snr{snr}_ov{int(ov * 100)}_{k:02d}"
            rng = np.random.default_rng(_seed(name, seed, mid))
            mix, truth = generate_mix(pools[lang], cents[lang], lang, n_spk, snr, ov, rng, naive=naive,
                                      source_floor=source_floor, profile=profile, mix_id=mid)
            sf.write(out / "audio" / f"{mid}.wav", mix, SR, subtype="PCM_16")
            (out / "truth" / f"{mid}.json").write_text(json.dumps(truth, ensure_ascii=False, indent=1), encoding="utf8")
            rows.append({k_: truth[k_] for k_ in ("id", "lang", "n_speakers", "snr_db", "overlap_prob", "overlap_ratio",
                                                  "duration", "rt60", "noise", "channel")})
    pd.DataFrame(rows).to_csv(out / "manifest.csv", index=False)
    print(f"wrote {len(rows)} mixes to {out}  ({sum(r['duration'] for r in rows) / 60:.1f} min)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--langs", nargs="+", default=["kn", "hi", "en"])
    ap.add_argument("--spk", nargs="+", type=int, default=[2, 3])
    ap.add_argument("--snr", nargs="+", type=float, default=[20, 12, 6])
    ap.add_argument("--overlap", nargs="+", type=float, default=[0.15])
    ap.add_argument("--per-cell", type=int, default=2)
    ap.add_argument("--naive", action="store_true")
    ap.add_argument("--source-floor", action="store_true")
    ap.add_argument("--profile", default="phone_narrow")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    build(a.name, a.split, a.langs, a.spk, a.snr, a.per_cell, a.overlap, a.naive, a.source_floor, a.profile, a.seed)


if __name__ == "__main__":
    main()
