# Handover: what is already done, by area

Everything below is finished and in this repo. Each member owns one area: read it, run the "reproduce" line yourself, and be able to answer the questions. Newer work is in `PLAN.md`. Setup: `README.md` quick start. Numbers come from `results/test_v1_indic-open/report.md` (72 held-out mixes) unless stated.

## The project in 5 lines
1. Task: transcribe noisy clinic conversations (Kannada, Hindi, English) and say who said each word.
2. Data: ClinicMix, our generator that mixes real read speech (FLEURS) with noise (ESC-50) into conversations with an exact answer key.
3. Method: detect speech, split by voice, transcribe each chunk. Compared with and without audio cleaning, for the "who" step and the "words" step separately.
4. Metric: cpWER (a word is wrong if the word or the speaker is wrong).
5. Result: splitting by speaker first is the big win (95.5% to 48.4%). Cleaning the audio did not help, so our hypothesis H1 was not supported.

---

## Aarush Verma: problem and earlier work (slides 1-3)
**Done:** framing of why speaker attribution matters in clinics; the three references checked: Wolff and Roter 2011 (37.6% across 13 studies), Chondhekar et al. arXiv 2512.17562, Khan et al. arXiv 2505.10879.
**Be able to explain:** why plain WER hides the problem; what is known about speaker diarisation in noise; why Indian languages are hard.
**Reproduce:** open each reference and match the number on the slide.
**Likely questions:** Why not just use an existing medical scribe? Why these three languages?

## Gaurav Shankar: hypothesis, systems, pre-registration (slides 3-4, 7)
**Done:** hypothesis H1 (clean audio helps the who step), the 2x2 design (clean or raw audio for WHO, clean or raw for WORDS), floor (Whisper alone) and upper bound (true turn times), `PREREG.md` with the decision rule: H1 is supported only if both confidence intervals are below zero. Dev/test discipline: tuned only on dev, test scored once.
**Files:** `PREREG.md`, `clinicmix/evaluate.py` (`DEFAULT_SYSTEMS`), `results/test_v1_freeze.json`.
**Reproduce:** read PREREG.md, then find each of the six systems in `report.md`.
**Likely questions:** Why pre-register? What would have counted as support? Why is the upper bound 41.2% and not 0?

## Dalvin Thomas: ClinicMix generator (slide 5)
**Done:** turn-taking Markov model with controllable overlap; one shared synthetic room, one shared noise bed (babble, ESC-50, fan, pink), one shared phone channel (band-pass plus mu-law); SNR 20, 12, 6 dB; overlap probability 0.15 and 0.6; pseudo-speakers for FLEURS (voice fingerprints clustered within gender); role voices forced to be distinct; exact truth JSON per mix. 72 test mixes (seed 2026), 18 dev mixes.
**Files:** `clinicmix/generate.py`, `scenes.py`, `channel.py`, `noise.py`, `corpus.py`, `tests/test_generate.py`.
**Reproduce:** `python -m clinicmix.generate`, then `pytest tests/`.
**Likely questions:** Why FLEURS has no speaker IDs and how you handled that; why the same room and noise for everyone; why read speech is a limit.

## Vishwanth Iyappan: scoring and statistics (slides 9-10)
**Done:** text normalisation; cpWER with best matching of output speakers to true speakers (Hungarian algorithm); attribution penalty (cpWER minus WER); wrong-speaker rate on correctly recognised words; paired bootstrap over recordings (5000 draws). Fixed a bug where word order made pooled WER exceed cpWER (added a chunk-then-word order key).
**H1 numbers:** predicted-best vs clean everything: -4.4 points, interval [-7.1, -1.8]. Vs clean nothing: -1.5, interval [-5.8, +3.3]. Verdict: not supported.
**Files:** `clinicmix/scoring.py`, `stats.py`, `text.py`, `report.py`, `tests/test_scoring.py`.
**Reproduce:** hand-compute cpWER on a two-speaker example and match the code.
**Likely questions:** Why a paired bootstrap? Why does the verdict need both intervals below zero?

## Johan Furtado: languages and recognisers (slides 11-12)
**Done:** recogniser choice: open Indic Whisper fine-tunes for Kannada and Hindi (IISc), small.en for English; faster-whisper with int8_float16 on the GTX 1650 (fp16 was about 3x slower); a per-mix cache and out-of-memory retry; the demo figure and transcript for mix `en_s3_snr12_ov60_00` (19 of 70 words under the wrong person for Whisper alone vs 1 of 115 for the front end).
**Per-language cpWER, clean nothing:** English 33.3%, Hindi 53.2%, Kannada 63.2%. Kannada upper bound is already 61.9%, so Kannada is limited by recognition, not by splitting.
**Files:** `clinicmix/asr.py`, `assemble.py`, `scripts/convert_whisper.py`, `scripts/make_demo.py`, `results/demo/`.
**Reproduce:** re-read the by-language table; open the demo html.
**Likely questions:** Why not Whisper large? Why does Kannada fail? What was the speaker-first cascade for?

## Dhruv Jha: role-play kit and annotation (slide 13)
**Done:** six fictional scenario cards (A to F), each with a built-in wrong-speaker trap (allergy, dose, symptom denial); consent text; recording protocol; scripts to import recordings, produce a draft annotation, and score; classification of safety-critical statements as CORRECT, WRONG-SPEAKER, UNSURE or MISSED.
**Files:** `docs/roleplay/`, `scripts/import_roleplay.py`, `draft_annotation.py`, `score_roleplay.py`, `clinicmix/critical.py`.
**Reproduce:** walk through `docs/roleplay/README.md` end to end on one test recording.
**Likely questions:** Why role-plays and not real patients? What does a second annotator tell you?

## Bhuvan Raju: limits, reproducibility, Q&A (slide 14)
**Done:** the honest-limits list; `CHANGELOG.md` (out-of-memory fix logged); `docs/QA.md` with 15 hard questions; README; file fingerprint of the test set.
**Limits to know cold:** Kannada has only about 3 distinct voices; English is US-accented; read speech, not clinical; the splitter is told the true number of speakers; the IndicConformer path is untested; English silence probe is 11.6 points, above our own 10-point bar.
**Files:** `README.md`, `docs/QA.md`, `CHANGELOG.md`, `scripts/freeze.py`.
**Reproduce:** run `bash run_all.sh` steps from the README on dev.

## Divjot Singh: integrity checks (slide 6)
**Done:** the silence probe (can within-turn pauses reveal the speaker?) and "one voice, two channels" (is a voice closer to itself on another channel than to another voice on the same channel?).
**Numbers:** silence probe, points above chance: naive mixing Kannada +38.0, Hindi +46.3, English +42.3; ClinicMix +4.4, +5.6, +11.6. One voice two channels: Kannada 87%, Hindi 90%, English 88% (60 trials each, coin flip is 50%).
**Files:** `clinicmix/checks.py`, `scripts/run_checks.py`, `results/checks.json`.
**Reproduce:** `python scripts/run_checks.py`.
**Likely questions:** Why is English over the bar and what did you do about it? (Tested flooring the source audio; no consistent gain.)

## Dhruv Kumar: splitter and denoiser (slide 7)
**Done:** Silero voice activity detection; 2.0 s windows every 0.5 s, each given a voice fingerprint (SpeechBrain ECAPA); agglomerative clustering with the true speaker count; Viterbi smoothing with a switch penalty; an "unsure" flag from a similarity margin; denoiser comparison (SepFormer chosen over noisereduce on dev); parameters tuned on dev only.
**Files:** `clinicmix/diarize.py`, `enhance.py`, `diar_metrics.py`, `scripts/tune_diarizer.py`, `scripts/frame_analysis.py`.
**Reproduce:** run the splitter on one dev mix and view the lanes figure.
**Likely questions:** Why not pyannote? (Gated; planned for the Kaggle run.) Why did cleaning not help?

## Kuleen Tripathi: headline result, environment, whole project (slide 8)
**Done:** the full pipeline wired together and run; environment (Python 3.10, GPU torch, data outside the synced folder); the test run and its resume after two crashes; the headline table and deck.
**Headline:** Whisper alone 95.5%; clean everything 52.9%; raw for who and clean for words 51.2%; predicted best 49.7%; clean nothing 48.4%; true turns 41.2%. Splitting by speaker closes about 87% of the gap to the upper bound.
**Reproduce:** regenerate `report.md` from `per_recording.csv`.
