"""Feature extraction shared by the rule layer and the ML layer."""
from __future__ import annotations

import math
from typing import Dict

import numpy as np

from .logs import ParsedLog

FEATURE_NAMES = ["frac_backward", "max_backward_norm", "max_gap_ratio", "gap_cv", "dup_frac", "unparsed_frac"]
ORDER_TOL_S = 1.0       # backward jumps smaller than this are ignored
_TRUNC_MEAN_FACTOR = 0.842  # mean of an exponential truncated at its 95th percentile / true mean


def gap_stats(times) -> Dict:
    """Gap statistics of a time series. `mu` is a robust estimate of the typical gap."""
    t = np.asarray(times, dtype=float)
    gaps = np.diff(t) if len(t) > 1 else np.array([])
    # Silence is measured against the latest time seen so far, so lines that were
    # backdated or shuffled do not create fake "gaps" when time jumps back to normal.
    runmax = np.maximum.accumulate(t) if len(t) else t
    fwd = t[1:] - runmax[:-1] if len(t) > 1 else np.array([])
    nonneg = fwd[fwd >= 0]
    if len(nonneg) >= 10:
        q = np.quantile(nonneg, 0.95)
        trunc = nonneg[nonneg <= q]
        mu = float(trunc.mean() / _TRUNC_MEAN_FACTOR) if len(trunc) else 1.0
    else:
        mu = float(nonneg.mean()) if len(nonneg) else 1.0
    mu = max(mu, 0.5)  # timestamps have 1-second resolution
    return {"gaps": gaps, "fwd": fwd, "runmax": runmax, "nonneg": nonneg, "mu": mu}


def extract(parsed: ParsedLog) -> np.ndarray:
    n_raw = max(len(parsed.raw), 1)
    n = len(parsed.times)
    if n < 3:
        return np.zeros(len(FEATURE_NAMES))
    st = gap_stats(parsed.times)
    gaps, nonneg, mu = st["gaps"], st["nonneg"], st["mu"]
    back = gaps[gaps < -ORDER_TOL_S]
    frac_backward = len(back) / (n - 1)
    max_backward_norm = float(-back.min() / mu) if len(back) else 0.0
    max_gap_ratio = float(nonneg.max() / (mu * math.log(max(n, 3)))) if len(nonneg) else 0.0
    gap_cv = float(nonneg.std() / nonneg.mean()) if len(nonneg) and nonneg.mean() > 0 else 0.0
    dup_frac = (len(parsed.raw) - len(set(parsed.raw))) / n_raw
    unparsed_frac = parsed.unparsed / n_raw
    return np.array([frac_backward, max_backward_norm, max_gap_ratio, gap_cv, dup_frac, unparsed_frac])
