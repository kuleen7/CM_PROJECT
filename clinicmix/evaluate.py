"""Run systems over a mix set and write per-recording scores.

Systems (names: <splitter>__<audio for who>__<audio for words>):
  whisper_alone              one speaker label for everything (the floor: speaker-blind)
  own__raw__raw  ...         our front end; 'who' decided from raw|clean audio, 'words' from raw|clean audio
  pyannote__raw__raw ...     pyannote 3.1 splitter (needs HF token)
  oracle__raw__raw           true turn times as the splitter (upper bound for attribution)
2x2 for H1 = {own, pyannote} x {raw,clean} x {raw,clean}."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

from . import asr, assemble, diarize, enhance, scoring
from .config import MIXES, RESULTS, CACHE, SR

DEFAULT_SYSTEMS = ["whisper_alone", "oracle__raw__raw",
                   "own__raw__raw", "own__clean__raw", "own__raw__clean", "own__clean__clean"]


def _variant_path(mix_dir, mid, variant, enhancer):
    p = mix_dir / "audio" / f"{mid}.wav"
    return p if variant == "raw" else enhance.enhanced_path(p, f"{mix_dir.name}_{mid}", enhancer)


def get_segments(mix_dir, truth, splitter, variant, enhancer, known_n):
    mid = truth["id"]
    n_spk = truth["n_speakers"] if known_n else None
    if splitter == "oracle":
        return diarize.oracle_diarize(truth)
    cf = CACHE / "diar" / splitter / f"{mix_dir.name}_{mid}_{variant}_{enhancer if variant != 'raw' else 'raw'}_{n_spk}.json"
    if cf.exists():
        return json.loads(cf.read_text())
    p = _variant_path(mix_dir, mid, variant, enhancer)
    if splitter == "own":
        x, _ = sf.read(p, dtype="float32")
        segs = diarize.own_diarize(x, n_spk=n_spk)
    elif splitter == "pyannote":
        segs = diarize.flag_overlaps(diarize.pyannote_diarize(str(p), n_spk=n_spk))
    else:
        raise ValueError(splitter)
    cf.parent.mkdir(parents=True, exist_ok=True)
    cf.write_text(json.dumps(segs))
    return segs


def run_system(mix_dir, truth, system, transcriber, enhancer, known_n):
    mid = truth["id"]
    if system == "whisper_alone":
        splitter, who, what = "none", "raw", "raw"
    else:
        splitter, who, what = system.split("__")
    px = _variant_path(mix_dir, mid, what, enhancer)
    x_words, _ = sf.read(px, dtype="float32")
    tag = f"{mix_dir.name}/{mid}_{what}_{enhancer if what != 'raw' else 'raw'}"
    if splitter == "none":      # speaker-blind floor: VAD chunks, everything labelled S0
        v = diarize.vad_mask(x_words)
        segs = [{"start": 0, "end": 0, "speaker": "S0", "unsure": False}]
        segs = _vad_segments(v)
    else:
        segs = get_segments(mix_dir, truth, splitter, who, enhancer, known_n)
    return assemble.transcribe_segments(x_words, segs, truth["lang"], transcriber, tag)


def _vad_segments(mask, hop=0.01):
    segs, a = [], None
    for i, v in enumerate(np.append(mask, False)):
        if v and a is None:
            a = i
        elif not v and a is not None:
            segs.append({"start": a * hop, "end": i * hop, "speaker": "S0", "unsure": False}); a = None
    return segs


def evaluate(mix_name, systems, asr_profile="indic-open", enhancer="sepformer", known_n=True, limit=None, tag=None):
    mix_dir = MIXES / mix_name
    truths = [json.loads(f.read_text(encoding="utf8")) for f in sorted((mix_dir / "truth").glob("*.json"))][:limit]
    rows = []
    transcriber = asr.Transcriber(asr_profile)
    for t in tqdm(truths, desc=mix_name):
        ref_turns = [{"speaker": u["speaker"], "start": u["start"], "tokens": u["tokens"]} for u in t["turns"]]
        for s in systems:
            hyp = run_system(mix_dir, t, s, transcriber, enhancer, known_n)
            sc = scoring.score_recording(ref_turns, hyp)
            rows.append({"mix": mix_name, "id": t["id"], "lang": t["lang"], "snr_db": t["snr_db"],
                         "n_speakers": t["n_speakers"], "overlap_ratio": t["overlap_ratio"], "system": s,
                         "asr": asr_profile, "enhancer": enhancer, **sc})
        transcriber.flush()          # a crash or Ctrl-C never loses finished work; re-running resumes from the cache
    transcriber.flush()
    print("ASR OOM retries:", getattr(transcriber, "oom_retries", 0), "| beam-1 fallbacks:", getattr(transcriber, "beam_fallbacks", 0))
    df = pd.DataFrame(rows)
    out = RESULTS / (tag or f"{mix_name}_{asr_profile}")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_recording.csv", index=False)
    print(df.groupby("system").apply(lambda g: pd.Series(scoring.rates(g.to_dict("records")))).round(3))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", required=True)
    ap.add_argument("--systems", nargs="+", default=DEFAULT_SYSTEMS)
    ap.add_argument("--asr", default="indic-open", help="profile: indic-open | indic-small | whisper-small | whisper-large-v3")
    ap.add_argument("--enhancer", default="sepformer")
    ap.add_argument("--unknown-n", action="store_true", help="do not tell the splitter how many speakers there are")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--tag")
    a = ap.parse_args()
    evaluate(a.mix, a.systems, a.asr, a.enhancer, not a.unknown_n, a.limit, a.tag)


if __name__ == "__main__":
    main()
