"""Closed-loop (CNN -> EMA -> Mamdani fuzzy -> G-code) runtime package.

Modules
-------
fast_inference   : Task 1 - GPU-side preprocessing + single forward pass.
ema_filter       : Task 2A - temporal EMA smoothing of the 3 probabilities.
fuzzy_controller : Task 2B - Mamdani controller with Abstention Gate.
runner           : glue code for the real-time loop.

The fine-tuning engine (Task 3) lives in ``finetune_engine.py`` at repo root.
"""

from closed_loop.ema_filter import ProbabilityEMATemporalFilter
from closed_loop.fuzzy_controller import (
    ControlStatus,
    FuzzyDecision,
    MamdaniFuzzyController,
)

__all__ = [
    "ProbabilityEMATemporalFilter",
    "ControlStatus",
    "FuzzyDecision",
    "MamdaniFuzzyController",
]
