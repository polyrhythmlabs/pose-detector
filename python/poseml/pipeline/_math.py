"""Small numeric helpers shared across the pipeline decoders."""

from __future__ import annotations

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Overflow-safe logistic (the clipped detector logits reach +-100, which overflows a
    naive fp32 exp). Evaluates exp only on the branch where it can't overflow."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out
