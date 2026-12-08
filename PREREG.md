# Pre-registration (frozen before the test mixes were scored)

Frozen: **2026-12-08**, after tuning on DEV mixes only and *before* any system was run on `test_v1`.
The freeze fingerprint (hashes of this file, the code, and the test set) is written to `results/test_v1_freeze.json` by `scripts/freeze.py`;
committing this file to git is the public timestamp.

## Question
Does cleaning noisy clinic audio help decide **who** is speaking while hurting recognition of **what** is said, so that
*clean for who, raw for words* beats both *clean everything* and *clean nothing*?

## Hypotheses
* **H1 (main).** At high noise (SNR <= 6 dB), the set-up `own__clean__raw` has lower cpWER than **both** `own__clean__clean` and `own__raw__raw`.
  **Decision rule.** Supported only if, for **each** of the two comparisons, the 95% paired-bootstrap interval of the cpWER difference
  (predicted-best minus other, resampling recordings, 5000 draws, seed 0) lies entirely **below zero**. Anything else = **not supported**, reported as such.
  If it fails we report the practical rule the data support instead of hiding it.
* **Provisional numeric target** (set from the dev baseline below, committed before the test run): predicted-best should be **at least 2 percentage points** lower cpWER than the better of the two comparators.
* **H2.** The ranking of the six systems by cpWER on `test_v1` is the same as on the role-plays (Spearman rho reported, n small). If not, we report that.
* **Checks (reported, not hypotheses).** Silence probe: ClinicMix excess-over-chance should be below 10 points and below the naive-mixing excess. One voice, two channels: triplet accuracy reported per language.

## What is fixed
| Item | Value |
|---|---|
| Test set | `test_v1`: 72 mixes, FLEURS **test** split, languages kn/hi/en x {2,3} speakers x SNR {20,12,6} dB x overlap p {0.15, 0.60} x 2 seeds; generator seed 2026; 82.4 min |
| Test-set fingerprint | `results/test_v1_fingerprint.json` (sha256 of truth+manifest and of audio) |
| Splitter ("own") | Silero VAD, ECAPA-TDNN windows 2.0 s / hop 0.5 s, average-linkage clustering with the **true number of speakers given**, Viterbi switch penalty 0.5, unsure margin 0.12 (chosen on dev) |
| Denoiser | SpeechBrain `sepformer-dns4-16k-enhancement` (chosen over spectral gating on dev) |
| Recogniser | `indic-open`: IISc Whisper-medium fine-tunes for Kannada and Hindi, Whisper small.en for English; beam 5; int8_float16 |
| Systems | whisper_alone (floor); own x {raw,clean} for who x {raw,clean} for words (the 2x2); oracle true turns (upper bound) |
| Metrics | cpWER (primary), plain WER, attribution penalty, wrong-speaker rate on correctly recognised words, coverage; text normalised identically for reference and hypothesis |
| Statistics | paired bootstrap over recordings (the unit of independence) |

## Dev baseline (18 mixes, 3 speakers; for context, not claims)
| System | cpWER | WER | wrong-speaker rate |
|---|---|---|---|
| Whisper alone | 101.4% | 43.5% | 54.2% |
| Clean nothing | 44.1% | 41.5% | 0.9% |
| Clean for who, raw for words | 45.6% | 40.9% | 3.9% |
| Raw for who, clean for words | 46.2% | 43.3% | 1.0% |
| Clean everything | 48.9% | 45.6% | 2.5% |
| True turns (upper bound) | 37.0% | 37.0% | 0.2% |

At SNR 6 dB on dev: clean nothing 62.8%, predicted best 65.5%, clean everything 69.9% cpWER. **Dev therefore gives no support to H1**
(it points the other way). We run the registered test anyway and report the outcome whichever way it falls.

## Exploratory (not pre-registered, always labelled so)
Unknown speaker count; pyannote 3.1; Whisper large-v3; IndicConformer; generic Whisper-small (no Indic fine-tune); per-language and per-overlap breakdowns;
frame-level confusion; overlap-flag coverage/risk trade-off; role-play results.

## Rules after the freeze
No change to splitter settings, denoiser, recogniser, metrics or the test set. Bug fixes only, each logged in `CHANGELOG.md` with the reason; if a fix changes any
reported number, the before/after is stated in the report.
