# Hard questions, honest answers

Answers marked **[RESULT]** depend on numbers from `results/test_v1_indic-open/report.md`; fill them from the final table, never from memory.

**1. Isn't this glue code?**
The components are existing tools (voice embeddings, Whisper, a denoiser) on purpose. What we built that did not exist: (a) a generator whose
mixes share one room/noise/channel, so models cannot cheat by recognising the recording channel; (b) two tests that *prove* that
(silence probe, one voice two channels); (c) a speaker-attributed metric pipeline that separates recognition errors from wrong-person errors; (d) a controlled test of the cleaning question.

**2. Where is the medicine?**
A scribe note is only as safe as its attribution. "No allergy" filed under the patient when the relative said it can lead to a wrong prescription.
Nearly 4 in 10 routine adult visits have a relative present (Wolff & Roter 2011, 13 studies). The error catalogue lists, for each role-play, the
safety-critical statements (allergy, dose, symptom, history) and whether each ended up under the right person. WER cannot see this error; cpWER can.

**3. Your data is fake.**
Partly, and we say so. The speech is real human speech (FLEURS read speech, Kannada, Hindi, English); the *mixing* is simulated so we get exact ground truth.
Synthetic mixes cannot tell us absolute error rates in a real clinic. They tell us how systems and noise conditions *rank*. The role-plays check that ranking (H2); neither replaces a clinical study.

**4. Is it recognition error or attribution error?**
We report both, separately: plain WER (words only, speakers ignored) and cpWER (words and speakers). Their difference is the **attribution penalty**.
Also the *wrong-speaker rate*: among words recognised correctly, the share filed under the wrong person. **[RESULT: values]**

**5. Isn't "cleaning hurts speech recognition" already known?**
Yes (Chondhekar et al. 2025 for medical ASR, English/Indian-English mock consultations), and cleaning helping speaker separation is also reported (Khan et al. 2025, classrooms).
Neither covers Kannada/Hindi, nor scores by who said what, nor tests both effects in one controlled 2x2 on the same audio. If our 2x2 disagrees with them, that is also a finding. **[RESULT: H1 verdict]**

**6. What can 10 to 20 role-plays tell you?**
Direction and rough size only, not precise rates. We report agreement between two annotators on a subset as the noise floor, and we use the role-plays for the
clinical error catalogue and the H2 rank-order check, not for headline accuracy.

**7. Why not use a real clinical dataset?**
No public multi-speaker Indian-language clinic audio with speaker labels exists to our knowledge, and real consultations need ethics approval and consent
that a one-semester course project cannot obtain. Hence synthetic + role-play, with the limits stated.

**8. Your Kannada has only three voices.**
Correct, and it is in the README: FLEURS Kannada contains about three distinct speakers per split, so Kannada mixes reuse the same voices. Kannada results therefore measure
robustness to noise and overlap for *those* voices, not speaker diversity. Kathbath (many speakers) is the fix once access is approved.

**9. Why did you freeze things before testing?**
To avoid tuning on the test. Splitter settings and the denoiser were chosen on dev mixes only; the test set was generated once from a fixed seed; H1's decision rule was committed to git before the test mixes were scored (`PREREG.md`).

**10. Why not just use pyannote?**
It is gated and needs a token, so it is an *additional* system (exploratory), not the pre-registered one. Our own front end is open, free and runs on a laptop. The harness runs pyannote too via `--systems pyannote__...`. **[RESULT if run]**

**11. Does "unsure" flagging work?**
Honest answer: it catches only a minority of true overlap frames at the setting we froze (about 15% of overlap frames at about 5% of speech flagged on dev). It is a coverage/risk dial, not an overlap detector. **[RESULT: test numbers]**

**12. What about cross-talk, code-mixing, accents, children, elderly voices?**
Not covered. Mixes are single-language; speakers are adults reading sentences; the English is US-accented. Role-plays include some mixing. We list this as future work, not a claim.

**13. Does ground truth have errors?**
Mix timing and text are exact by construction. Pseudo-speaker identities come from clustering (FLEURS has no speaker ids); we keep only core utterances and require clearly different voices per mix.
Role-play transcripts are human-annotated; agreement reported.

**14. Could the models have seen FLEURS in training?**
Possibly: Whisper-family models and the IISc fine-tunes may have seen FLEURS-like data. That inflates absolute WER performance, not the *comparison between set-ups*, which uses identical audio and recogniser across arms.

**15. What would you do with another month?**
Kathbath for many Kannada voices; real consented clinic audio; IndicConformer and pyannote on Kaggle with the same harness; a trained overlap detector; code-mixed turns.
