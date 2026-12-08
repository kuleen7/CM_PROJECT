# Who Said What: ClinicMix

**Speaker-attributed transcription for noisy multi-speaker clinic audio (Kannada, Hindi, English).**
Group 9, Computing for Medicine, IIIT Delhi.

In an Indian OPD the doctor, the patient and a relative talk together over background noise. A scribe can write every
word correctly and still file a relative's *"no allergy"* under the patient. Word error rate (WER) does not count that as
an error. **cpWER** (concatenated minimum-permutation WER) does.

## What is in this repo

| Piece | Where | What it is |
|---|---|---|
| **ClinicMix generator** | `clinicmix/generate.py` | Builds noisy 2-3 speaker consultations from real read speech (FLEURS: Kannada, Hindi, English) with exact who-spoke-when and word ground truth. Every speaker in a mix shares **one room, one noise bed, one phone-style channel**. |
| **Two "no cheating" checks** | `clinicmix/checks.py` | (a) *silence probe*: can between-word pauses reveal the speaker? (b) *one voice, two channels*: does the splitter follow the voice or the channel? |
| **Front end** | `clinicmix/diarize.py`, `enhance.py`, `assemble.py` | Voice-based splitter. Cleaned audio can be used **only to decide who speaks**; raw audio is used for the words. Ambiguous or overlapping stretches are flagged **unsure**. |
| **Baselines** | `clinicmix/evaluate.py` | Whisper alone (floor), splitter + recogniser, true turn times (upper bound), optional pyannote 3.1. |
| **Scoring** | `clinicmix/scoring.py`, `stats.py` | cpWER, plain WER, attribution penalty, wrong-speaker rate on correctly recognised words, coverage, paired bootstrap over recordings. |
| **Role-play kit** | `docs/roleplay/`, `scripts/*roleplay*` | Scenario cards, annotation workflow, clinical error catalogue. |

## Hypotheses (frozen in `PREREG.md` before the test mixes were generated)
* **H1 (main).** At high noise, cleaning audio only to decide *who* speaks, and using raw audio for the *words*, gives lower cpWER than cleaning everything or cleaning nothing. If not, we report that as the finding.
* **H2.** ClinicMix ranks systems and noise conditions in the same order as real role-plays. If not, we report that.

## Quick start (about 10 minutes plus downloads)
```bash
python -m venv venv && venv/Scripts/activate           # Python 3.10 recommended
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python scripts/check_env.py
python scripts/fetch_data.py                            # FLEURS (kn, hi, en) + ESC-50 noise, ~2 GB
python -m pytest -q                                     # scoring tests
bash run_all.sh                                         # generate -> checks -> evaluate -> report
```
Data and caches live in `~/cm_data` (override with `CM_DATA`). GPU not required but strongly advised; on a free Kaggle T4
see `notebooks/kaggle_run.md`.

## Honest limitations
* **Synthetic mixes plus a few role-plays; no real clinic audio, no patient data.** Role-plays show direction and rough size only.
* **FLEURS is read speech** (clear, sentence-length turns), not spontaneous clinical talk; the medical content comes from the role-plays and the error catalogue.
* **FLEURS has no speaker ids.** Pseudo-speakers come from voice clustering, and **Kannada has only ~3 distinct voices per split**, so Kannada mixes reuse the same voices. English is US-accented (not Indian English).
* **All components are existing tools.** Our contribution is the benchmark, the shortcut checks and the cleaning finding, not a new model.
* Kannada recognition degrades fast with noise; we calibrated noise levels (SNR 20/12/6 dB) so results stay informative.
