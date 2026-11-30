"""Task 2A - Temporal EMA filter for the 3 output probabilities.

    p_bar_t = alpha * p_t + (1 - alpha) * p_bar_{t-1}

* Cold start: ``p_bar_0 = p_0`` (initialising with zeros would drag the
  probabilities towards "Bad" for the first frames and trigger false actions).
* Non-finite inputs are rejected (state is left untouched) so one corrupted
  frame cannot poison the filter.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


class ProbabilityEMATemporalFilter:
    def __init__(self, alpha: float = 0.35, num_outputs: int = 3):
        if not (0.0 < float(alpha) <= 1.0):
            raise ValueError("alpha must be in (0, 1]")
        if num_outputs <= 0:
            raise ValueError("num_outputs must be > 0")
        self.alpha = float(alpha)
        self.num_outputs = int(num_outputs)
        self.state: Optional[np.ndarray] = None
        self.num_updates = 0

    # ------------------------------------------------------------------
    def update(self, probs: Sequence[float]) -> np.ndarray:
        """Feed one raw probability vector and return the smoothed one (copy)."""
        p = np.asarray(probs, dtype=np.float64).reshape(-1)
        if p.size != self.num_outputs:
            raise ValueError(f"Expected {self.num_outputs} probabilities, got {p.size}")
        if not np.all(np.isfinite(p)):
            raise ValueError(f"Non-finite probabilities: {p}")
        p = np.clip(p, 0.0, 1.0)

        if self.state is None:
            self.state = p
        else:
            self.state = self.alpha * p + (1.0 - self.alpha) * self.state
        self.num_updates += 1
        return self.state.astype(np.float32)

    __call__ = update

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Call on new layer / pause / after a long HOLD streak."""
        self.state = None
        self.num_updates = 0

    @property
    def value(self) -> Optional[np.ndarray]:
        return None if self.state is None else self.state.astype(np.float32)

    @property
    def effective_window(self) -> float:
        """Approximate number of frames averaged: (2 - alpha) / alpha."""
        return (2.0 - self.alpha) / self.alpha

    def __repr__(self) -> str:  # pragma: no cover
        return f"ProbabilityEMATemporalFilter(alpha={self.alpha}, state={self.value})"
