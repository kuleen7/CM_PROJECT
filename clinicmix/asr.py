"""Speech recognition. Backend: faster-whisper (CTranslate2). Hugging Face Whisper fine-tunes (e.g. IISc's
Kannada/Hindi models) are converted once to CTranslate2 and cached.

ASR PROFILES choose a model per language:
  indic-open     : IISc Whisper fine-tunes for Kannada and Hindi (open), Whisper small.en for English
  whisper-small  : the same generic multilingual Whisper small for every language
  whisper-large-v3 : generic multilingual large-v3 (needs a bigger GPU, e.g. Kaggle T4)"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from .config import CACHE, WHISPER_LANG
from .text import normalize

PROFILES = {
    "indic-open": {"kn": "vasista22/whisper-kannada-medium", "hi": "vasista22/whisper-hindi-medium", "en": "small.en"},
    "indic-small": {"kn": "vasista22/whisper-kannada-small", "hi": "vasista22/whisper-hindi-small", "en": "small.en"},
    "indic-conformer": {"kn": "ai4bharat/indic-conformer-600m-multilingual", "hi": "ai4bharat/indic-conformer-600m-multilingual", "en": "small.en"},
    "whisper-small": {"kn": "small", "hi": "small", "en": "small"},
    "whisper-large-v3": {"kn": "large-v3", "hi": "large-v3", "en": "large-v3"},
}
_MODELS = {}


def _cuda_dlls():
    """CTranslate2 needs cuBLAS/cuDNN 12 on the DLL path; reuse the ones shipped with torch / pip."""
    if sys.platform != "win32":
        return
    import site
    cands = [Path(torch.__file__).parent / "lib"]
    for sp in site.getsitepackages():
        cands += list((Path(sp) / "nvidia").glob("*/bin"))
    for c in cands:
        if c.exists():
            os.add_dll_directory(str(c))
            os.environ["PATH"] = str(c) + os.pathsep + os.environ["PATH"]


def ct2_dir(model_id: str) -> str:
    """Local CTranslate2 directory for a model id (converting Hugging Face fine-tunes on first use)."""
    if "/" not in model_id or model_id.startswith("Systran/"):
        return model_id
    out = CACHE / "ct2" / model_id.replace("/", "__")
    if not (out / "model.bin").exists():
        from ctranslate2.converters import TransformersConverter
        from huggingface_hub import list_repo_files
        have = set(list_repo_files(model_id))
        copy = [f for f in ("tokenizer.json", "preprocessor_config.json") if f in have]
        out.parent.mkdir(parents=True, exist_ok=True)
        TransformersConverter(model_id, copy_files=copy, load_as_float16=True).convert(str(out), quantization="float16", force=True)
    return str(out)


_CONF = None


def _conformer_transcribe(x, lang):
    """AI4Bharat IndicConformer (gated: needs HF_TOKEN + accepted terms). CTC decoding, returns text."""
    global _CONF
    if _CONF is None:
        from transformers import AutoModel
        _CONF = AutoModel.from_pretrained("ai4bharat/indic-conformer-600m-multilingual", trust_remote_code=True,
                                          token=os.environ.get("HF_TOKEN"))
        if torch.cuda.is_available():
            _CONF = _CONF.to("cuda")
    wav = torch.from_numpy(np.asarray(x, np.float32))[None]
    if torch.cuda.is_available():
        wav = wav.to("cuda")
    return str(_CONF(wav, WHISPER_LANG[lang], "ctc"))


def get_model(model_id, device=None, compute_type=None):
    from faster_whisper import WhisperModel
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    compute_type = compute_type or ("int8_float16" if device == "cuda" else "int8")
    key = (model_id, device, compute_type)
    if key not in _MODELS:
        if device == "cuda":
            _cuda_dlls()
            # keep only one big model on a small GPU
            _MODELS.clear()
            torch.cuda.empty_cache()
        _MODELS[key] = WhisperModel(ct2_dir(model_id), device=device, compute_type=compute_type)
    return _MODELS[key]


def model_for(profile: str, lang: str) -> str:
    return PROFILES[profile][lang] if profile in PROFILES else profile


class Transcriber:
    """Transcribe audio snippets with an on-disk cache keyed by (profile, mix, variant, start, end)."""

    def __init__(self, profile="indic-open", beam=5):
        self.profile, self.beam = profile, beam
        self._caches = {}

    def _cache(self, lang, tag):
        k = (lang, tag)
        if k not in self._caches:
            f = CACHE / "asr" / self.profile.replace("/", "_") / f"{tag.replace('/', '__')}.json"
            self._caches[k] = (f, json.loads(f.read_text(encoding="utf8")) if f.exists() else {})
        return self._caches[k]

    def flush(self):
        for f, d in self._caches.values():
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(d, ensure_ascii=False), encoding="utf8")

    def __call__(self, x: np.ndarray, lang: str, tag: str, start: float, end: float) -> str:
        if torch.cuda.is_available() and getattr(self, "_last_tag", None) != tag:
            torch.cuda.empty_cache()          # give CTranslate2 the memory PyTorch cached for the denoiser/embedder
            self._last_tag = tag
        f, d = self._cache(lang, tag)
        key = f"{start:.2f}_{end:.2f}"
        if key not in d:
            mid = model_for(self.profile, lang)
            if mid.startswith("ai4bharat/indic-conformer"):
                d[key] = normalize(_conformer_transcribe(x, lang))
                return d[key]
            m = get_model(mid)
            x = np.asarray(x, np.float32)
            for attempt, beam in enumerate((self.beam, self.beam, 1)):
                try:
                    segs, _ = m.transcribe(x, language=WHISPER_LANG[lang], beam_size=beam,
                                           condition_on_previous_text=False, without_timestamps=True, vad_filter=False,
                                           no_speech_threshold=0.9, compression_ratio_threshold=2.8)
                    d[key] = normalize(" ".join(s.text for s in segs))
                    break
                except RuntimeError as e:          # GPU out of memory on a small card: free caches and retry
                    if "out of memory" not in str(e).lower() or attempt == 2:
                        raise
                    import gc
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    self.oom_retries = getattr(self, "oom_retries", 0) + 1
                    if attempt == 1:
                        self.beam_fallbacks = getattr(self, "beam_fallbacks", 0) + 1
        return d[key]
