# Changelog (post-freeze)

Bug fixes after the 2026-12-08 freeze are logged here with the reason and effect on reported numbers.

- 2026-12-08 (after freeze): the test run crashed with a CUDA out-of-memory error at mix 35 of 72 on the 4 GB GPU. Fix: release PyTorch's cached GPU memory before each ASR pass and retry an OOM chunk (same settings; beam 1 only as a last resort, counted and reported). No change to splitter, denoiser, recogniser, metrics or test set. The run resumes from the on-disk cache. Reported counts of retries/fallbacks are printed by `clinicmix.evaluate`.
