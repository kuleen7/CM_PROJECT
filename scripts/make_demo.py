"""Find the most instructive clip and render the demo figure.
   python scripts/make_demo.py --mix test_v1 --system own__raw__raw [--id ID]
Without --id it picks the mix with the most right-word-wrong-person errors while recognition is decent."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from clinicmix import asr, demo, scoring
from clinicmix.config import MIXES, RESULTS
from clinicmix.evaluate import run_system


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mix", default="test_v1"); ap.add_argument("--system", default="own__raw__raw")
    ap.add_argument("--asr", default="indic-open"); ap.add_argument("--enhancer", default="sepformer"); ap.add_argument("--id")
    a = ap.parse_args()
    d = MIXES / a.mix
    tr = asr.Transcriber(a.asr)
    ids = [a.id] if a.id else [f.stem for f in sorted((d / "truth").glob("*.json"))]
    best = None
    for i in ids:
        t = json.loads((d / "truth" / f"{i}.json").read_text(encoding="utf8"))
        hyp = run_system(d, t, a.system, tr, a.enhancer, True)
        ws, st, _ = scoring.word_status(t["turns"], hyp)
        score = st.count("wrong_speaker") - 0.5 * st.count("recognition_error") / max(len(st), 1) * 10
        if best is None or score > best[0]:
            best = (score, i, t, hyp)
    _, i, t, hyp = best
    out = RESULTS / "demo"; out.mkdir(parents=True, exist_ok=True)
    stats = demo.lanes(t, hyp, out / f"{i}_{a.system}.png", f"{i}  |  {a.system}")
    (out / f"{i}_{a.system}.html").write_text(demo.transcript_html(t, hyp), encoding="utf8")
    print(i, stats)


if __name__ == "__main__":
    main()
