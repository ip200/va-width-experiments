"""
Checks the smoothed-bootstrap estimator of calibration instability used in
src/real_data_calibration_support.py against the true sampling SD of the
Venn--Abers midpoint, computed by Monte Carlo over fresh calibration sets,
both on a full calibration set and after strong local thinning.
"""
import os
import sys
import numpy as np

curr_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(curr_dir), "src"))

from fast_venn_abers import exact_va_probs
from real_data_calibration_support import make_smoothed_calibration_curve, smoothed_bootstrap_sd

S0 = 0.5


def _theta(s):
    return 1.0 / (1.0 + np.exp(-4.0 * (s - 0.5)))


def _draw(rng, n):
    s = rng.uniform(0.0, 1.0, size=n)
    return s, rng.binomial(1, _theta(s)).astype(float)


def _thin(rng, s, frac):
    nbr = np.abs(s - S0) <= 0.05
    keep = ~nbr
    idx = np.flatnonzero(nbr)
    keep[rng.choice(idx, max(2, int(len(idx) * frac)), replace=False)] = True
    return keep


def _check(frac):
    rng = np.random.default_rng(3)
    n, pt = 4000, np.array([S0])
    truth = []
    for _ in range(800):
        s, y = _draw(rng, n)
        k = _thin(rng, s, frac)
        truth.append(exact_va_probs(s[k], y[k], pt)[2][0])
    truth = np.std(truth, ddof=1)
    ratios = []
    for _ in range(15):
        s, y = _draw(rng, n)
        k = _thin(rng, s, frac)
        curve = make_smoothed_calibration_curve(s, y)
        ratios.append(smoothed_bootstrap_sd(s[k], pt, curve, 150, rng)[0] / truth)
    ratios = np.array(ratios)
    assert 0.85 < ratios.mean() < 1.15
    assert ratios.std() / ratios.mean() < 0.15


def test_smoothed_bootstrap_full_calibration_set():
    _check(1.0)


def test_smoothed_bootstrap_after_strong_local_thinning():
    _check(0.125)
