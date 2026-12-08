"""Convert a Hugging Face Whisper fine-tune to CTranslate2 (fp16) for faster-whisper.
   python scripts/convert_whisper.py vasista22/whisper-kannada-medium"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from clinicmix.asr import ct2_dir

if __name__ == "__main__":
    for m in sys.argv[1:]:
        print(m, "->", ct2_dir(m))
