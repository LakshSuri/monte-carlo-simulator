"""Sampling uncertainty for independent simulation outcomes."""

import math
from statistics import NormalDist
from typing import NamedTuple

import numpy as np


class MeanEstimate(NamedTuple):
    mean: float
    standard_error: float
    lower: float
    upper: float
    absolute_error: float


def estimate_mean(values, target, confidence=0.95):
    """Approximate normal interval for the mean and error against a benchmark."""
    x = np.asarray(values, dtype=float)

    if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all():
        raise ValueError("Provide at least two finite outcomes in one dimension")

    if not math.isfinite(target) or not 0 < confidence < 1:
        raise ValueError("Use a finite target and confidence between zero and one")

    mean = float(x.mean())
    se = float(x.std(ddof=1)) / math.sqrt(x.size)
    margin = -NormalDist().inv_cdf((1 - confidence) / 2) * se

    return MeanEstimate(
        mean,
        se,
        mean - margin,
        mean + margin,
        abs(mean - target)
    )
