import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from clinicmix import generate, scenes, channel
from clinicmix.config import SR


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    d = tmp_path_factory.mktemp("wav")
    rng = np.random.default_rng(0)
    rows, cents = [], {}
    for v in range(4):
        f0 = 120 + 40 * v
        c = np.zeros(192); c[v] = 1.0; cents[f"v{v}"] = c
        for k in range(10):
            t = np.arange(int(SR * 3)) / SR
            x = 0.1 * np.sin(2 * np.pi * f0 * t) * (np.sin(2 * np.pi * 2 * t) > -0.3) + 0.002 * rng.standard_normal(len(t))
            p = d / f"v{v}_{k}.wav"
            sf.write(p, x.astype(np.float32), SR)
            rows.append(dict(voice=f"v{v}", uid=f"v{v}_{k}", path=str(p), dur=3.0, text="a b c d e", tokens=["a", "b", "c", "d", "e"], gender="f"))
    return pd.DataFrame(rows), cents


def test_truth_is_consistent(pool):
    df, cents = pool
    mix, t = generate.generate_mix(df, cents, "en", 3, 12, 0.6, np.random.default_rng(1), mix_id="t")
    assert np.isfinite(mix).all() and np.abs(mix).max() <= 1.0
    assert len(set(t["roles"].values())) == 3                      # three different voices for three roles
    for u in t["turns"]:
        assert 0 <= u["start"] < u["end"] <= t["duration"] + 1e-6
        assert len(u["tokens"]) == 5
    assert abs(len(mix) / SR - t["duration"]) < 0.01


def test_deterministic(pool):
    df, cents = pool
    a, ta = generate.generate_mix(df, cents, "en", 2, 6, 0.15, np.random.default_rng(5))
    b, tb = generate.generate_mix(df, cents, "en", 2, 6, 0.15, np.random.default_rng(5))
    assert np.array_equal(a, b) and ta["turns"] == tb["turns"]


def test_snr_is_respected(pool):
    df, cents = pool
    from clinicmix import noise
    rng = np.random.default_rng(0)
    speech = 0.1 * np.sin(2 * np.pi * 200 * np.arange(SR * 4) / SR).astype(np.float32)
    bed = rng.standard_normal(SR * 4).astype(np.float32)
    y, g = noise.add_at_snr(speech, bed, 6.0)
    got = 20 * np.log10(channel.active_rms(speech) / channel.active_rms(g * bed))
    assert abs(got - 6.0) < 0.1


def test_overlap_only_when_requested():
    rng = np.random.default_rng(0)
    durs = [5.0] * 8
    spans = scenes.timeline(durs, ["doctor", "patient"] * 4, 0.0, rng)
    assert scenes.overlap_seconds(spans) == 0
    spans = scenes.timeline(durs, ["doctor", "patient"] * 4, 1.0, rng)
    assert scenes.overlap_seconds(spans) > 5
