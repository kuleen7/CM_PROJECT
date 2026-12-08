"""Frame-level analysis on a mix set (cheap, no ASR): speaker confusion by noise/overlap, and the 'unsure' flag trade-off.
   python scripts/frame_analysis.py --mix test_v1 --enhancer sepformer"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd, soundfile as sf
from clinicmix import diarize, enhance
from clinicmix.config import MIXES, RESULTS
from clinicmix.diar_metrics import frame_metrics


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mix", default="test_v1"); ap.add_argument("--enhancer", default="sepformer")
    ap.add_argument("--unknown-n", action="store_true"); a = ap.parse_args()
    d = MIXES / a.mix
    rows = []
    for f in sorted((d / "truth").glob("*.json")):
        t = json.loads(f.read_text(encoding="utf8"))
        p = d / "audio" / f"{t['id']}.wav"
        for variant in ("raw", "clean"):
            src = p if variant == "raw" else enhance.enhanced_path(p, f"{d.name}_{t['id']}", a.enhancer)
            w = diarize.window_embeddings(sf.read(src, dtype="float32")[0], win=diarize.OWN_PARAMS["win"])
            for margin in (0.0, 0.06, 0.12, 0.2, 0.3):
                segs = diarize.diarize_from_embeddings(w, None if a.unknown_n else t["n_speakers"], margin=margin,
                                                       penalty=diarize.OWN_PARAMS["penalty"])
                rows.append({"id": t["id"], "lang": t["lang"], "snr": t["snr_db"], "ov": t["overlap_prob"], "n_spk": t["n_speakers"],
                             "variant": variant, "margin": margin, **frame_metrics(t, segs)})
    df = pd.DataFrame(rows)
    out = RESULTS / f"frame_analysis_{a.mix}{'_unknownN' if a.unknown_n else ''}.csv"
    df.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    m = df[df.margin == 0.12]
    print("speaker confusion (frames with one true speaker), margin 0.12")
    print(m.pivot_table(index="snr", columns="variant", values="confusion").round(3))
    print(m.pivot_table(index="lang", columns="variant", values="confusion").round(3))
    print(m.pivot_table(index="ov", columns="variant", values="confusion").round(3))
    print("unsure flag trade-off (raw)")
    print(df[df.variant == "raw"].groupby("margin")[["unsure_share", "overlap_flagged"]].mean().round(3))


if __name__ == "__main__":
    main()
