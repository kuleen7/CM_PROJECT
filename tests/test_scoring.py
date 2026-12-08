from clinicmix.scoring import score_recording, rates, cp_errors
from clinicmix.text import normalize


def turns():
    return [
        {"speaker": "doctor", "start": 0, "tokens": "any allergy to medicines".split()},
        {"speaker": "patient", "start": 4, "tokens": "penicillin gave me a rash".split()},
        {"speaker": "daughter", "start": 8, "tokens": "no allergy".split()},
    ]


def hyp(words_spk):
    return [{"word": w, "start": i, "speaker": s, "unsure": False} for i, (w, s) in enumerate(words_spk)]


def test_plain_wer_zero_but_cpwer_catches_misattribution():
    # the "no allergy" said by the daughter is filed under the patient (the headline failure)
    h = [(w, "S1") for w in "any allergy to medicines".split()]
    h += [(w, "S2") for w in "penicillin gave me a rash no allergy".split()]
    r = score_recording(turns(), hyp(h))
    assert r["pooled_err"] == 0
    assert r["cp_err"] == 4            # 2 extra under patient + 2 missing under daughter
    assert r["n_ref"] == 11
    assert abs(rates([r])["cpWER"] - 4 / 11) < 1e-9


def test_perfect():
    h = [(w, "A") for w in "any allergy to medicines".split()]
    h += [(w, "B") for w in "penicillin gave me a rash".split()]
    h += [(w, "C") for w in "no allergy".split()]
    r = score_recording(turns(), hyp(h))
    assert r["cp_err"] == 0 and r["att_wrong"] == 0


def test_label_permutation_invariance():
    a = {"x": "a b c".split(), "y": "d e".split()}
    b = {"p": "d e".split(), "q": "a b c".split()}
    assert cp_errors(a, b)[0] == 0


def test_extra_hyp_speaker_costs_insertions():
    a = {"x": "a b c".split()}
    b = {"p": "a b c".split(), "q": "z z".split()}
    assert cp_errors(a, b)[0] == 2


def test_normalize_keeps_indic_marks():
    kn = "ತಮ್ಮ ರೆಕ್ಕೆಗಳನ್ನು, ಹಿಂದಕ್ಕೆ!"
    assert normalize(kn) == "ತಮ್ಮ ರೆಕ್ಕೆಗಳನ್ನು ಹಿಂದಕ್ಕೆ"
    assert normalize("Don't Stop.") == "dont stop"
