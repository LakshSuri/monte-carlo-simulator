"""Peak-to-trough declines for simulated balances."""

import numpy as np


def maximum_drawdown(paths):
    """Return one loss fraction per row, including the initial balance."""

    values = np.asarray(paths, dtype=float)

    if values.ndim != 2 or values.size == 0:
        raise ValueError("Provide a nonempty matrix of paths")

    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Balances must be finite and nonnegative")

    if np.any(values[:, 0] == 0):
        raise ValueError("Starting balances must be positive")

    peaks = np.maximum.accumulate(values, axis=1)

    return np.max((peaks - values) / peaks, axis=1)
