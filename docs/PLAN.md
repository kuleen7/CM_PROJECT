# Plan to 11 Dec 2026 (Group 9, Who Said What)

Each member has an **area** (study it, reproduce one result yourself, present its slide) and **new work** (a thing you produce before the 10th). Once done, your row on the contributions slide (slide 15) is simply what you did below. Write it in your own words and only claim what you did.

| Member | Area owned | Reproduce yourself | New work | Deadline | Slide |
|---|---|---|---|---|---|
| Aarush Verma | Problem and earlier work | Open every reference and confirm the numbers on slides 2-3 | Record role-play cards A and B (>= 4 recordings) | 9 Dec | 1, 2 |
| Gaurav Shankar | Hypothesis and systems compared | Explain the 2x2 design and the floor and upper bound in your own words | Run the Kaggle T4 notebook (`notebooks/kaggle_run.md`) with the HF token and send the output | 9 Dec | 3, 4 |
| Dalvin Thomas | ClinicMix generator | `python -m clinicmix.generate` on dev, then `pytest tests/` | Record cards C and D (>= 4 recordings); collect signed consent from every speaker | 9 Dec | 5 |
| Vishwanth Iyappan | Scoring and statistics | Hand-compute cpWER for one short example; check it against `clinicmix/scoring.py` | Record cards E and F (>= 3 recordings) | 9 Dec | 9, 10 |
| Johan Furtado | Languages and recognisers | Re-read the per-language table in `results/test_v1_indic-open/report.md` | Check the Hindi phrases on the cards with a native speaker; fix the duplicate roll number 2023263 | 9 Dec | 11, 12 |
| Dhruv Jha | Role-play annotation | Read `docs/roleplay/README.md` | Annotate all role-plays with `scripts/draft_annotation.py` | 9-10 Dec | 13 |
| Bhuvan Raju | Limits and honest caveats | Read PREREG.md and the limits slide; list each caveat in your own words | Check the Kannada phrases on the cards; confirm your roll number | 9 Dec | 14 |
| Divjot Singh | Integrity checks (silence probe, one voice two channels) | `python scripts/run_checks.py` | Second annotation of 3-5 role-plays; mark critical statements (`critical_template.csv`) | 10 Dec | 6, 15, 16 |
| Dhruv Kumar | Speaker splitter and denoiser | Run the splitter on one dev mix and view the lanes figure | Run the Q&A drill on `docs/QA.md`; typo pass on the deck | 10 Dec | 7 |
| Kuleen Tripathi | Headline result and whole-project owner | Re-run the test report from cached results | HF token and terms (pyannote 3.1, IndicConformer, Parrotlet, Kathbath); confirm rubric and slot length | 8 Dec | 8 |

## Timeline
- 8 Dec: HF token, consent forms, native-speaker checks started.
- 9 Dec: all recording done; Kaggle run sent.
- 10 Dec: annotation and second annotation done; role-play scores filled into slide 13; Q&A drill; every member's contribution row written.
- 11 Dec: present.

## Fallback
If fewer than 8 role-plays are annotated by the end of 10 Dec, replace slide 13 with one sentence in Limits: role-plays remain future work.
