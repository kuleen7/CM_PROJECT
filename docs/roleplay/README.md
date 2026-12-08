# Role-play recording kit (10-20 recordings)

Why: ClinicMix is synthetic. Role-plays are our only "real room" evidence, and the source of our **clinical error catalogue**
(safety-critical statements filed under the wrong person). No real patients, ever.

## What to record (per recording, 2-4 minutes)
1. Pick a card from [cards.md](cards.md). Three people: **doctor, patient, relative** (2-person version: drop the relative).
2. Speak naturally in **Kannada / Hindi / English** (mostly Kannada; mix of languages across recordings). Use the card's *facts*, not a script.
3. Include the **trap** on the card, and at least **two interruptions or overlaps** (relative cuts in while the patient answers).
4. One phone on the table about 1 m from everyone, voice-recorder app, **mono is fine**. Do not edit or trim.
5. Make the room realistically noisy: fan on, door open to a corridor, TV or people talking in the next room, a tap running. Vary this across recordings; note it in `meta.csv`.
6. File name `rp01.m4a`, `rp02.m4a`, ... Everyone who speaks signs the consent below.

## What to annotate (30-40 min per recording, split the work)
1. `python scripts/draft_annotation.py rp01.m4a --lang kn --speakers 3 > rp01.csv` gives a draft: `start,end,speaker,text`.
2. Open `rp01.csv` in Excel/Sheets. Fix the **text** (type what was actually said, in the original script), set `speaker` to `doctor` / `patient` / `relative`, fix times. Keep one row per turn; overlapping rows are fine.
3. A **second person** annotates 3-5 recordings independently, to report agreement (see below).
4. List safety-critical statements in `critical.csv` (`id,speaker,phrase,why`): the facts from the card, with who really said them.
5. Import and score:
```
python scripts/import_roleplay.py roleplay_raw --name roleplay
python -m clinicmix.evaluate --mix roleplay --asr indic-open --tag roleplay
python scripts/score_roleplay.py --mix roleplay --critical critical.csv
```

## Agreement (report it honestly)
Annotator A vs annotator B on the same 3-5 recordings: compute the cpWER of A's transcript against B's
(`clinicmix.scoring.score_recording`). That number is the noise floor: no system result below it can be trusted.

## `meta.csv`
```
id,lang,noise,notes
rp01,kn,ceiling fan + corridor,card A
```

## Consent (read aloud on the recording, then sign)
"I agree that this role-play recording, in which I act a fictional doctor/patient/relative, may be used for our course
project and released openly (audio and transcript) for research. I understand it contains no real patient information
and that I can withdraw before release."  Name / signature / date for every speaker. Keep the sheet; do **not** commit it.
