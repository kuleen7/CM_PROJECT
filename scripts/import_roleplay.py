"""Turn role-play recordings + hand annotations into a ClinicMix-format evaluation set.

Folder layout you provide (one pair per recording):
    roleplay_raw/rp01.m4a            any audio format (phone recording)
    roleplay_raw/rp01.csv            columns: start,end,speaker,text      (seconds; speaker = doctor|patient|relative)
Optional per-recording info in roleplay_raw/meta.csv: id,lang,noise,notes     (lang = kn|hi|en)

    python scripts/import_roleplay.py roleplay_raw --name roleplay

Writes <CM_DATA>/mixes/roleplay/{audio,truth}/ so every evaluation command works unchanged:
    python -m clinicmix.evaluate --mix roleplay --systems ... --asr indic-open
"""
import argparse, csv, json, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from clinicmix.config import MIXES
from clinicmix.text import normalize
from clinicmix.scenes import overlap_seconds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder"); ap.add_argument("--name", default="roleplay"); ap.add_argument("--lang", default="kn")
    a = ap.parse_args()
    src, out = Path(a.folder), MIXES / a.name
    (out / "audio").mkdir(parents=True, exist_ok=True); (out / "truth").mkdir(exist_ok=True)
    meta = {}
    if (src / "meta.csv").exists():
        meta = {r["id"]: r for r in csv.DictReader(open(src / "meta.csv", encoding="utf8"))}
    n = 0
    for c in sorted(src.glob("*.csv")):
        if c.name == "meta.csv":
            continue
        rid = c.stem
        audio = next((p for p in src.glob(rid + ".*") if p.suffix.lower() not in (".csv", ".txt")), None)
        if audio is None:
            print("no audio for", rid); continue
        wav = out / "audio" / f"{rid}.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(audio), "-ac", "1", "-ar", "16000", str(wav)], check=True)
        turns = []
        for r in csv.DictReader(open(c, encoding="utf8")):
            toks = normalize(r["text"]).split()
            if toks:
                turns.append({"speaker": r["speaker"].strip().lower(), "voice": r["speaker"].strip().lower(), "uid": f"{rid}_{len(turns)}",
                              "start": float(r["start"]), "end": float(r["end"]), "text": " ".join(toks), "tokens": toks, "gender": "", "pauses": []})
        spans = [(t["start"], t["end"]) for t in turns]
        info = meta.get(rid, {})
        truth = {"id": rid, "lang": info.get("lang", a.lang), "n_speakers": len({t["speaker"] for t in turns}), "snr_db": None,
                 "overlap_prob": None, "duration": max(e for _, e in spans), "noise": info.get("noise", "real"),
                 "channel": "real phone", "naive": False, "overlap_ratio": overlap_seconds(spans) / max(sum(e - s for s, e in spans), 1e-9),
                 "roles": {}, "turns": turns}
        (out / "truth" / f"{rid}.json").write_text(json.dumps(truth, ensure_ascii=False, indent=1), encoding="utf8"); n += 1
    print(f"imported {n} recordings -> {out}")


if __name__ == "__main__":
    main()
