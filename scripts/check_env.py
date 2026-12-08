"""Sanity-check the environment (GPU, ffmpeg, data, models). Run: python scripts/check_env.py"""
import shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from clinicmix.config import FLEURS, DATA
import torch
print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("ffmpeg", bool(shutil.which("ffmpeg")), "| data dir", DATA, "| FLEURS present", FLEURS.exists())
