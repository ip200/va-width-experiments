"""
Checks the m-out-of-n subsampling estimator of calibration instability used in
src/real_data_calibration_support.py against the true sampling SD of the
Venn--Abers midpoint, computed by Monte Carlo over fresh calibration sets.
"""
import os
import sys
import numpy as np

curr_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(curr_dir), "src"))

from fast_venn_abers import exact_va_probs
from real_data_calibration_support import subsampling_sd


def _draw(rng, n):
    s = rng.uniform(0.0, 1.0, size=n)
    return s, rng.binomial(1, 0.2 + 0.6 * s)


def test_subsampling_sd_tracks_true_sampling_sd():
    rng = np.random.default_rng(7)
    n, pts = 2000, np.array([0.3, 0.5, 0.7])
    truth = np.std([exact_va_probs(*_draw(rng, n), pts)[2] for _ in range(1000)], axis=0, ddof=1)
    ratios = np.array([subsampling_sd(*_draw(rng, n), pts, 200, rng) / truth for _ in range(20)])
    # Mildly conservative-low on average, and far less noisy than the bootstrap.
    assert 0.80 < ratios.mean() < 1.05
    assert ratios.std() / ratios.mean() < 0.15
