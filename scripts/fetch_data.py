"""Download FLEURS (Kannada, Hindi, English; dev+test) and ESC-50 noise. ~2 GB, resumable. No token needed.
   python scripts/fetch_data.py [--langs kn_in hi_in en_us]"""
import argparse, sys, tarfile, zipfile
from pathlib import Path
from urllib.request import urlopen, Request
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from clinicmix.config import DATA, FLEURS

HF = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/{l}/{what}"
ESC = "https://github.com/karoldvl/ESC-50/archive/master.zip"


def get(url, dest: Path):
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print("downloading", url)
    with urlopen(Request(url, headers={"User-Agent": "clinicmix"})) as r, open(dest, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--langs", nargs="+", default=["kn_in", "hi_in", "en_us"])
    ap.add_argument("--no-esc", action="store_true"); a = ap.parse_args()
    for l in a.langs:
        for s in ("dev", "test"):
            d = FLEURS / l
            get(HF.format(l=l, what=f"{s}.tsv"), d / f"{s}.tsv")
            if not (d / s / s).exists():
                get(HF.format(l=l, what=f"audio/{s}.tar.gz"), d / f"{s}.tar.gz")
                (d / s).mkdir(exist_ok=True)
                with tarfile.open(d / f"{s}.tar.gz") as t:
                    t.extractall(d / s)
    if not a.no_esc and not (DATA / "esc50").exists():
        get(ESC, DATA / "esc50.zip")
        with zipfile.ZipFile(DATA / "esc50.zip") as z:
            z.extractall(DATA / "esc50")
    print("data ready in", DATA)


if __name__ == "__main__":
    main()
