"""Paths and global constants. Data lives outside the repo (set CM_DATA to move it)."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("CM_DATA", Path.home() / "cm_data"))
FLEURS = DATA / "fleurs"
MIXES = DATA / "mixes"          # generated audio + truth
CACHE = DATA / "cache"          # embeddings, ASR outputs, enhanced audio
RESULTS = REPO / "results"

SR = 16000
LANGS = {"kn": "kn_in", "hi": "hi_in", "en": "en_us"}   # FLEURS folders
WHISPER_LANG = {"kn": "kn", "hi": "hi", "en": "en"}
