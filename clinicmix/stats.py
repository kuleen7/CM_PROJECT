"""Paired bootstrap over recordings (the unit of independence is the recording, not the word)."""
import numpy as np


def paired_bootstrap(rows_a, rows_b, key_err="cp_err", key_n="n_ref", n_boot=5000, seed=0):
    """rows_a/rows_b: aligned per-recording dicts. Returns mean diff (a-b) of corpus error rate + 95% CI."""
    assert len(rows_a) == len(rows_b)
    ea = np.array([r[key_err] for r in rows_a], float)
    eb = np.array([r[key_err] for r in rows_b], float)
    n = np.array([r[key_n] for r in rows_a], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n), size=(n_boot, len(n)))
    d = ea[idx].sum(1) / n[idx].sum(1) - eb[idx].sum(1) / n[idx].sum(1)
    point = ea.sum() / n.sum() - eb.sum() / n.sum()
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"diff": float(point), "lo": float(lo), "hi": float(hi), "excludes_zero": bool(lo > 0 or hi < 0)}


def boot_ci(rows, key_err="cp_err", key_n="n_ref", n_boot=5000, seed=0):
    e = np.array([r[key_err] for r in rows], float)
    n = np.array([r[key_n] for r in rows], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n), size=(n_boot, len(n)))
    d = e[idx].sum(1) / n[idx].sum(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(e.sum() / n.sum()), float(lo), float(hi)
