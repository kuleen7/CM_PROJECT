"""Make annotating faster: auto-draft start,end,speaker,text for a recording. A human then corrects it in Excel/Sheets.
    python scripts/draft_annotation.py recording.m4a --lang kn --speakers 3 > rp01.csv
Speakers come out as S0,S1,S2: rename them to doctor/patient/relative while correcting."""
import argparse, csv, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import soundfile as sf
from clinicmix import asr, assemble, diarize
from clinicmix.config import SR


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("audio"); ap.add_argument("--lang", default="kn")
    ap.add_argument("--speakers", type=int); ap.add_argument("--asr", default="indic-open")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "x.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", a.audio, "-ac", "1", "-ar", str(SR), str(wav)], check=True)
        x, _ = sf.read(wav, dtype="float32")
    segs = assemble.merge_segments(diarize.own_diarize(x, n_spk=a.speakers))
    tr = asr.Transcriber(a.asr)
    w = csv.writer(sys.stdout); w.writerow(["start", "end", "speaker", "text"])
    for g in segs:
        text = tr(x[int(g["start"] * SR): int(g["end"] * SR)], a.lang, "draft/" + Path(a.audio).stem, g["start"], g["end"])
        w.writerow([f"{g['start']:.2f}", f"{g['end']:.2f}", g["speaker"], text])


if __name__ == "__main__":
    main()
