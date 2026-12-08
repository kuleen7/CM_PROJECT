"""Score systems on the role-plays and build the clinical error catalogue.
    python scripts/score_roleplay.py --mix roleplay --critical critical.csv --asr indic-open
Prints cpWER per system and lists every safety-critical statement with its outcome."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from clinicmix import asr, critical
from clinicmix.config import MIXES, RESULTS
from clinicmix.evaluate import run_system, DEFAULT_SYSTEMS


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mix", default="roleplay"); ap.add_argument("--critical", required=True)
    ap.add_argument("--asr", default="indic-open"); ap.add_argument("--enhancer", default="sepformer")
    ap.add_argument("--systems", nargs="+", default=["whisper_alone", "own__raw__raw", "own__clean__raw"])
    a = ap.parse_args()
    mix_dir = MIXES / a.mix
    st = critical.load_statements(a.critical)
    tr = asr.Transcriber(a.asr)
    rows = []
    for f in sorted((mix_dir / "truth").glob("*.json")):
        t = json.loads(f.read_text(encoding="utf8"))
        for s in a.systems:
            hyp = run_system(mix_dir, t, s, tr, a.enhancer, True)
            for r in critical.classify(t["turns"], hyp, st.get(t["id"], [])):
                rows.append({"id": t["id"], "system": s, **r})
    tr.flush()
    df = pd.DataFrame(rows)
    out = RESULTS / f"{a.mix}_critical"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "catalogue.csv", index=False, encoding="utf-8-sig")
    print(pd.crosstab(df.system, df.outcome))


if __name__ == "__main__":
    main()
