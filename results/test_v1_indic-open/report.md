# Results: test_v1_indic-open

## All mixes
| system | n_mixes | cpWER | WER | attribution_penalty | wrong_speaker_rate | coverage |
|---|---|---|---|---|---|---|
| True turn times (upper bound) | 72 | 41.2% | 41.2% | -0.0% | 0.7% | 100.0% |
| Clean everything | 72 | 52.9% | 47.2% | 5.7% | 5.2% | 98.5% |
| Clean for WHO, raw for WORDS (predicted best) | 72 | 49.7% | 43.3% | 6.4% | 5.5% | 98.5% |
| Raw for who, clean for words | 72 | 51.2% | 46.8% | 4.4% | 4.1% | 98.6% |
| Clean nothing | 72 | 48.4% | 43.2% | 5.3% | 4.2% | 98.7% |
| Whisper alone (no speaker info) | 72 | 95.5% | 45.9% | 49.6% | 44.1% | 100.0% |

## By lang
| system | lang | n_mixes | cpWER | WER | wrong_speaker_rate |
|---|---|---|---|---|---|
| True turn times (upper bound) | en | 24 | 24.8% | 24.8% | 0.7% |
| True turn times (upper bound) | hi | 24 | 43.6% | 43.6% | 0.8% |
| True turn times (upper bound) | kn | 24 | 61.9% | 61.8% | 0.5% |
| Clean everything | en | 24 | 37.6% | 33.2% | 3.2% |
| Clean everything | hi | 24 | 59.5% | 50.6% | 8.6% |
| Clean everything | kn | 24 | 64.9% | 62.4% | 3.6% |
| Clean for WHO, raw for WORDS (predicted best) | en | 24 | 34.1% | 28.9% | 3.5% |
| Clean for WHO, raw for WORDS (predicted best) | hi | 24 | 54.0% | 44.7% | 8.6% |
| Clean for WHO, raw for WORDS (predicted best) | kn | 24 | 65.7% | 62.5% | 3.8% |
| Raw for who, clean for words | en | 24 | 37.0% | 33.3% | 3.0% |
| Raw for who, clean for words | hi | 24 | 56.5% | 50.0% | 6.4% |
| Raw for who, clean for words | kn | 24 | 63.5% | 61.9% | 2.3% |
| Clean nothing | en | 24 | 33.3% | 28.5% | 2.8% |
| Clean nothing | hi | 24 | 53.2% | 45.3% | 6.7% |
| Clean nothing | kn | 24 | 63.2% | 61.6% | 1.9% |
| Whisper alone (no speaker info) | en | 24 | 95.7% | 27.5% | 42.1% |
| Whisper alone (no speaker info) | hi | 24 | 99.0% | 47.5% | 48.9% |
| Whisper alone (no speaker info) | kn | 24 | 89.4% | 70.9% | 36.7% |

## By snr_db
| system | snr_db | n_mixes | cpWER | WER | wrong_speaker_rate |
|---|---|---|---|---|---|
| True turn times (upper bound) | 6 | 24 | 54.5% | 54.6% | 0.8% |
| True turn times (upper bound) | 12 | 24 | 36.1% | 36.1% | 0.4% |
| True turn times (upper bound) | 20 | 24 | 32.8% | 32.8% | 0.9% |
| Clean everything | 6 | 24 | 66.7% | 63.8% | 4.8% |
| Clean everything | 12 | 24 | 45.1% | 41.3% | 3.2% |
| Clean everything | 20 | 24 | 46.7% | 36.2% | 7.4% |
| Clean for WHO, raw for WORDS (predicted best) | 6 | 24 | 62.3% | 58.1% | 5.3% |
| Clean for WHO, raw for WORDS (predicted best) | 12 | 24 | 42.7% | 38.1% | 3.5% |
| Clean for WHO, raw for WORDS (predicted best) | 20 | 24 | 43.8% | 33.4% | 7.6% |
| Raw for who, clean for words | 6 | 24 | 66.4% | 62.8% | 5.8% |
| Raw for who, clean for words | 12 | 24 | 43.9% | 43.0% | 0.4% |
| Raw for who, clean for words | 20 | 24 | 42.9% | 34.4% | 6.4% |
| Clean nothing | 6 | 24 | 63.8% | 58.6% | 5.8% |
| Clean nothing | 12 | 24 | 38.6% | 37.5% | 0.4% |
| Clean nothing | 20 | 24 | 42.7% | 33.1% | 6.5% |
| Whisper alone (no speaker info) | 6 | 24 | 95.8% | 58.7% | 38.8% |
| Whisper alone (no speaker info) | 12 | 24 | 95.9% | 41.0% | 45.8% |
| Whisper alone (no speaker info) | 20 | 24 | 94.8% | 37.7% | 46.0% |

## By n_speakers
| system | n_speakers | n_mixes | cpWER | WER | wrong_speaker_rate |
|---|---|---|---|---|---|
| True turn times (upper bound) | 2 | 36 | 42.0% | 42.4% | 0.6% |
| True turn times (upper bound) | 3 | 36 | 40.4% | 40.0% | 0.8% |
| Clean everything | 2 | 36 | 49.4% | 48.1% | 1.4% |
| Clean everything | 3 | 36 | 56.5% | 46.2% | 9.0% |
| Clean for WHO, raw for WORDS (predicted best) | 2 | 36 | 46.1% | 44.4% | 1.8% |
| Clean for WHO, raw for WORDS (predicted best) | 3 | 36 | 53.4% | 42.1% | 9.1% |
| Raw for who, clean for words | 2 | 36 | 49.0% | 47.5% | 1.8% |
| Raw for who, clean for words | 3 | 36 | 53.4% | 46.1% | 6.4% |
| Clean nothing | 2 | 36 | 46.4% | 43.8% | 2.1% |
| Clean nothing | 3 | 36 | 50.6% | 42.5% | 6.2% |
| Whisper alone (no speaker info) | 2 | 36 | 90.4% | 46.7% | 40.3% |
| Whisper alone (no speaker info) | 3 | 36 | 100.8% | 45.1% | 47.8% |

## H1 (pre-registered) at SNR <= 6.0 dB
```
{
 "own__clean__clean": {
  "diff": -0.04419191919191923,
  "lo": -0.07076286679935852,
  "hi": -0.017919401953701643,
  "excludes_zero": true
 },
 "own__raw__raw": {
  "diff": -0.0145202020202021,
  "lo": -0.058336044711197875,
  "hi": 0.033201513055949164,
  "excludes_zero": false
 },
 "supported": false
}
```