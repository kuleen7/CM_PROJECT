# Results: dev_v1_indic-open

## All mixes
| system | n_mixes | cpWER | WER | attribution_penalty | wrong_speaker_rate | coverage |
|---|---|---|---|---|---|---|
| True turn times (upper bound) | 18 | 37.0% | 37.0% | -0.0% | 0.2% | 100.0% |
| Clean everything | 18 | 48.9% | 45.6% | 3.3% | 2.5% | 99.0% |
| Clean for WHO, raw for WORDS (predicted best) | 18 | 45.6% | 40.9% | 4.7% | 3.9% | 99.1% |
| Raw for who, clean for words | 18 | 46.2% | 43.3% | 2.9% | 1.0% | 98.2% |
| Clean nothing | 18 | 44.1% | 41.5% | 2.6% | 0.9% | 98.5% |
| Whisper alone (no speaker info) | 18 | 101.4% | 43.5% | 57.9% | 54.2% | 100.0% |

## By lang
| system | lang | n_mixes | cpWER | WER | wrong_speaker_rate |
|---|---|---|---|---|---|
| True turn times (upper bound) | en | 6 | 17.4% | 17.8% | 0.0% |
| True turn times (upper bound) | hi | 6 | 33.5% | 33.3% | 0.3% |
| True turn times (upper bound) | kn | 6 | 70.4% | 70.4% | 0.6% |
| Clean everything | en | 6 | 39.4% | 35.4% | 2.6% |
| Clean everything | hi | 6 | 43.8% | 41.3% | 1.1% |
| Clean everything | kn | 6 | 71.1% | 67.6% | 6.6% |
| Clean for WHO, raw for WORDS (predicted best) | en | 6 | 35.9% | 30.4% | 3.2% |
| Clean for WHO, raw for WORDS (predicted best) | hi | 6 | 39.3% | 34.5% | 4.2% |
| Clean for WHO, raw for WORDS (predicted best) | kn | 6 | 70.4% | 67.0% | 5.2% |
| Raw for who, clean for words | en | 6 | 33.0% | 28.2% | 2.1% |
| Raw for who, clean for words | hi | 6 | 43.1% | 41.1% | 0.0% |
| Raw for who, clean for words | kn | 6 | 70.1% | 68.3% | 0.6% |
| Clean nothing | en | 6 | 30.4% | 26.8% | 1.8% |
| Clean nothing | hi | 6 | 40.8% | 38.6% | 0.0% |
| Clean nothing | kn | 6 | 69.2% | 67.4% | 0.5% |
| Whisper alone (no speaker info) | en | 6 | 107.1% | 22.9% | 55.7% |
| Whisper alone (no speaker info) | hi | 6 | 101.1% | 40.6% | 54.0% |
| Whisper alone (no speaker info) | kn | 6 | 93.8% | 77.5% | 47.6% |

## By snr_db
| system | snr_db | n_mixes | cpWER | WER | wrong_speaker_rate |
|---|---|---|---|---|---|
| True turn times (upper bound) | 6 | 6 | 52.4% | 52.6% | 0.0% |
| True turn times (upper bound) | 12 | 6 | 26.1% | 25.8% | 0.2% |
| True turn times (upper bound) | 20 | 6 | 31.9% | 32.1% | 0.4% |
| Clean everything | 6 | 6 | 69.9% | 65.3% | 3.6% |
| Clean everything | 12 | 6 | 35.6% | 32.0% | 3.7% |
| Clean everything | 20 | 6 | 40.5% | 39.0% | 0.2% |
| Clean for WHO, raw for WORDS (predicted best) | 6 | 6 | 65.5% | 57.4% | 9.4% |
| Clean for WHO, raw for WORDS (predicted best) | 12 | 6 | 33.7% | 30.3% | 3.5% |
| Clean for WHO, raw for WORDS (predicted best) | 20 | 6 | 36.8% | 34.5% | 0.0% |
| Raw for who, clean for words | 6 | 6 | 62.9% | 60.3% | 1.3% |
| Raw for who, clean for words | 12 | 6 | 36.3% | 33.3% | 1.6% |
| Raw for who, clean for words | 20 | 6 | 38.6% | 35.6% | 0.0% |
| Clean nothing | 6 | 6 | 62.8% | 58.9% | 1.0% |
| Clean nothing | 12 | 6 | 36.6% | 34.0% | 1.5% |
| Clean nothing | 20 | 6 | 31.9% | 30.8% | 0.0% |
| Whisper alone (no speaker info) | 6 | 6 | 97.5% | 59.5% | 57.5% |
| Whisper alone (no speaker info) | 12 | 6 | 105.4% | 29.3% | 54.0% |
| Whisper alone (no speaker info) | 20 | 6 | 101.2% | 41.5% | 51.9% |

## By n_speakers
| system | n_speakers | n_mixes | cpWER | WER | wrong_speaker_rate |
|---|---|---|---|---|---|
| True turn times (upper bound) | 3 | 18 | 37.0% | 37.0% | 0.2% |
| Clean everything | 3 | 18 | 48.9% | 45.6% | 2.5% |
| Clean for WHO, raw for WORDS (predicted best) | 3 | 18 | 45.6% | 40.9% | 3.9% |
| Raw for who, clean for words | 3 | 18 | 46.2% | 43.3% | 1.0% |
| Clean nothing | 3 | 18 | 44.1% | 41.5% | 0.9% |
| Whisper alone (no speaker info) | 3 | 18 | 101.4% | 43.5% | 54.2% |

## H1 (pre-registered) at SNR <= 6.0 dB
```
{
 "own__clean__clean": {
  "diff": -0.04358655043586557,
  "lo": -0.08108108108108103,
  "hi": -0.004335260115607031,
  "excludes_zero": true
 },
 "own__raw__raw": {
  "diff": 0.0273972602739726,
  "lo": -0.03008595988538687,
  "hi": 0.1266490765171504,
  "excludes_zero": false
 },
 "supported": false
}
```