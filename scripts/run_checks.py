"""Run both integrity checks and save results/checks.json.
   python scripts/run_checks.py --split test --out results/checks.json"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from clinicmix import checks, generate
from clinicmix.config import MIXES
from clinicmix.corpus import with_pseudo_speakers


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="test"); ap.add_argument("--out", default="results/checks.json")
    ap.add_argument("--per-cell", type=int, default=6); a = ap.parse_args()
    res = {"silence_probe": {}, "one_voice_two_channels": {}}
    for kind, naive in (("naive_mixing", True), ("clinicmix", False)):
        name = f"checks_{kind}_{a.split}"
        if not (MIXES / name / "manifest.csv").exists():
            generate.build(name, a.split, ["kn", "hi", "en"], [3], [12], a.per_cell, [0.15], naive=naive, seed=7)
        for lang in ("kn", "hi", "en"):
            sub = MIXES / name
            # probe each language separately by filtering truth files
            import numpy as np
            tmp = MIXES / f"{name}_{lang}"
            if not tmp.exists():
                (tmp / "audio").mkdir(parents=True); (tmp / "truth").mkdir()
                for f in (sub / "truth").glob(f"{lang}_*.json"):
                    (tmp / "truth" / f.name).write_text(f.read_text(encoding="utf8"), encoding="utf8")
                    (tmp / "audio" / f"{f.stem}.wav").write_bytes((sub / "audio" / f"{f.stem}.wav").read_bytes())
            res["silence_probe"].setdefault(kind, {})[lang] = checks.silence_probe(tmp, min_pause=0.1)
    for lang in ("kn", "hi", "en"):
        pool, _ = with_pseudo_speakers(lang, a.split)
        res["one_voice_two_channels"][lang] = checks.one_voice_two_channels(pool, n_anchors=60)
    Path(a.out).parent.mkdir(exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
