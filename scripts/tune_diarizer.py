"""Tune the splitter on DEV mixes only (frame-level metric, no ASR).
   python scripts/tune_diarizer.py --mix dev_v1 --enhancer sepformer"""
import argparse, itertools, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, soundfile as sf
from clinicmix import diarize, enhance
from clinicmix.config import MIXES
from clinicmix.diar_metrics import frame_metrics


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mix", default="dev_v1"); ap.add_argument("--enhancer", default="sepformer")
    ap.add_argument("--unknown-n", action="store_true"); a = ap.parse_args()
    d = MIXES / a.mix
    truths = [json.loads(f.read_text(encoding="utf8")) for f in sorted((d / "truth").glob("*.json"))]
    audio = {}
    for t in truths:
        p = d / "audio" / f"{t['id']}.wav"
        audio[(t["id"], "raw")] = sf.read(p, dtype="float32")[0]
        audio[(t["id"], "clean")] = sf.read(enhance.enhanced_path(p, f"{d.name}_{t['id']}", a.enhancer), dtype="float32")[0]
    rows = []
    for win in (2.0, 2.5, 3.0):
        W = {k: diarize.window_embeddings(x, win=win) for k, x in audio.items()}
        for penalty, margin in itertools.product([0.0, 0.1, 0.25, 0.5], [0.06, 0.12, 0.2]):
            for (mid, variant), w in W.items():
                t = next(t for t in truths if t["id"] == mid)
                segs = diarize.diarize_from_embeddings(w, n_spk=None if a.unknown_n else t["n_speakers"], margin=margin, penalty=penalty)
                rows.append({"win": win, "penalty": penalty, "margin": margin, "variant": variant, "id": mid, "snr": t["snr_db"],
                             "lang": t["lang"], "ov": t["overlap_prob"], **frame_metrics(t, segs)})
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    g = df.groupby(["win", "penalty", "margin", "variant"])[["confusion", "unsure_share", "overlap_flagged"]].mean().round(3)
    print(g.unstack("variant").to_string())
    df.to_csv(Path(__file__).resolve().parent.parent / "results" / f"tune_diarizer_{a.mix}.csv", index=False)


if __name__ == "__main__":
    main()
