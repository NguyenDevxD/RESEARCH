"""Task 2B - Mamdani fuzzy controller with an Abstention Gate.

Inputs  : the 3 (EMA-smoothed) probabilities ``P(Good)`` for
          ``[uniformity, continuity, adhesion]`` (label 1 = Good, as in
          ``predict.py``).
Outputs : crisp increments ``d_flow`` (%), ``d_speed`` (%), ``d_z`` (mm) and
          optionally ``d_hotend`` (deg C), plus the G-code to send.

Pipeline
--------
1. Validate input (finite, 3 values) -> otherwise ``HOLD_INVALID_INPUT``.
2. Fuzzify every probability into {Bad, Uncertain, Good}.
   ``Uncertain`` is a triangle on [0.30, 0.70] peaking at 0.50.
3. **Abstention Gate**: if ``mu_Uncertain`` (max over heads by default) is
   above ``abstention_threshold`` (0.75) -> ``HOLD_INSUFFICIENT_EVIDENCE``,
   all deltas = 0 and NO G-code is produced.
4. Rule base: the full 2^3 Good/Bad table (``fuzzy/fuzzy_rules.py`` 7 rules +
   an explicit all-Bad rule), T-norm = min, implication = min,
   aggregation = max, centroid defuzzification.
5. Safety: absolute clamping against ``limits`` using ``current_params`` and a
   deadband; if nothing exceeds the deadband -> ``NO_ACTION``.

G-code semantics (Marlin / Klipper):
    M221 S<flow %>  absolute flow multiplier
    M220 S<feed %>  absolute feed-rate multiplier
    M290 Z<dz>      RELATIVE baby-step (the Colab demo wrongly sent the absolute value)
    M104 S<temp>    hot-end target (disabled by default: slow thermal dynamics)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

INPUT_NAMES = ("uniformity", "continuity", "adhesion")
OUTPUT_NAMES = ("flow", "speed", "z", "hotend")


def safe_trimf(x, a: float, b: float, c: float) -> np.ndarray:
    """Vectorised triangular MF that tolerates shoulders (a == b or b == c)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.zeros_like(x)
    if b > a:
        m = (x >= a) & (x <= b)
        y[m] = (x[m] - a) / (b - a)
    if c > b:
        m = (x >= b) & (x <= c)
        y[m] = np.maximum(y[m], (c - x[m]) / (c - b))
    y[x == b] = 1.0
    return np.clip(y, 0.0, 1.0)


class ControlStatus(str, Enum):
    ADJUST = "ADJUST"                                  # G-code emitted
    NO_ACTION = "NO_ACTION"                            # confident, change below deadband
    HOLD_INSUFFICIENT_EVIDENCE = "HOLD_INSUFFICIENT_EVIDENCE"  # Abstention Gate fired
    HOLD_INVALID_INPUT = "HOLD_INVALID_INPUT"          # NaN / wrong shape


@dataclass
class FuzzyDecision:
    status: ControlStatus
    emit_gcode: bool
    d_flow: float = 0.0
    d_speed: float = 0.0
    d_z: float = 0.0
    d_hotend: float = 0.0
    new_params: Dict[str, float] = field(default_factory=dict)
    gcode: List[str] = field(default_factory=list)
    uncertainty: Dict[str, float] = field(default_factory=dict)
    memberships: Dict[str, Dict[str, float]] = field(default_factory=dict)
    rule_strengths: Dict[str, float] = field(default_factory=dict)
    reason: str = ""

    @property
    def deltas(self) -> Dict[str, float]:
        return {"d_flow": self.d_flow, "d_speed": self.d_speed, "d_z": self.d_z, "d_hotend": self.d_hotend}

    def to_dict(self) -> dict:
        d = asdict(self)
        d["status"] = self.status.value
        return d


# --- Rule base -------------------------------------------------------------------
# (U, C, A) -> output term per (flow, speed, z, hotend).
# Physical meaning (cf. rule_mapping_24.csv):
#   U Bad  ~ over-extrusion        -> flow down / speed up
#   C Bad  ~ under-extrusion/gaps  -> flow up / speed down
#   A Bad  ~ nozzle too far        -> z down (closer), hotend up
#   U & C Bad ~ nozzle too close   -> z up, flow up
#   all Bad   ~ unknown/critical   -> only slow down strongly (no z / flow gamble)
G, B = "Good", "Bad"
DEFAULT_RULES: Tuple[Tuple[Tuple[str, str, str], Tuple[str, str, str, str]], ...] = (
    ((G, G, G), ("ZE", "ZE", "ZE", "ZE")),
    ((B, G, G), ("NS", "PS", "ZE", "ZE")),
    ((G, B, G), ("PS", "NS", "ZE", "ZE")),
    ((G, G, B), ("ZE", "ZE", "NS", "PS")),
    ((B, B, G), ("PS", "ZE", "PS", "ZE")),
    ((B, G, B), ("NS", "ZE", "NS", "PS")),
    ((G, B, B), ("PS", "NS", "NS", "PS")),
    ((B, B, B), ("ZE", "NM", "ZE", "ZE")),
)


@dataclass
class OutputUniverse:
    lo: float
    hi: float
    terms: Dict[str, Tuple[float, float, float]]
    samples: int = 401

    def grid(self) -> np.ndarray:
        return np.linspace(self.lo, self.hi, self.samples)


def _pct_universe() -> OutputUniverse:
    return OutputUniverse(-10.0, 10.0, {
        "NM": (-10.0, -6.0, -2.0), "NS": (-6.0, -3.0, 0.0), "ZE": (-1.5, 0.0, 1.5),
        "PS": (0.0, 3.0, 6.0), "PM": (2.0, 6.0, 10.0),
    })


DEFAULT_UNIVERSES: Dict[str, OutputUniverse] = {
    "flow": _pct_universe(),                       # % points per control step
    "speed": _pct_universe(),
    "z": OutputUniverse(-0.05, 0.05, {             # mm per control step
        "NM": (-0.05, -0.03, -0.01), "NS": (-0.03, -0.015, 0.0), "ZE": (-0.005, 0.0, 0.005),
        "PS": (0.0, 0.015, 0.03), "PM": (0.01, 0.03, 0.05),
    }),
    "hotend": OutputUniverse(-10.0, 10.0, {        # deg C per control step
        "NM": (-10.0, -6.0, -2.0), "NS": (-6.0, -3.0, 0.0), "ZE": (-1.0, 0.0, 1.0),
        "PS": (0.0, 3.0, 6.0), "PM": (2.0, 6.0, 10.0),
    }),
}

DEFAULT_LIMITS: Dict[str, Tuple[float, float]] = {
    "flow": (70.0, 150.0),      # M221 %
    "speed": (50.0, 150.0),     # M220 %
    "z": (-0.30, 0.30),         # cumulative baby-step offset, mm
    "hotend": (180.0, 260.0),   # deg C (fuzzy/config.py)
}

DEFAULT_DEADBAND: Dict[str, float] = {"flow": 0.5, "speed": 0.5, "z": 0.005, "hotend": 1.0}


class MamdaniFuzzyController:
    def __init__(
        self,
        bad_mf: Tuple[float, float, float] = (0.0, 0.0, 0.45),
        uncertain_mf: Tuple[float, float, float] = (0.30, 0.50, 0.70),
        good_mf: Tuple[float, float, float] = (0.55, 1.0, 1.0),
        abstention_threshold: float = 0.75,
        uncertainty_aggregation: str = "max",
        min_rule_strength: float = 0.05,
        rules=DEFAULT_RULES,
        universes: Optional[Mapping[str, OutputUniverse]] = None,
        limits: Optional[Mapping[str, Tuple[float, float]]] = None,
        deadband: Optional[Mapping[str, float]] = None,
        enable_hotend: bool = False,
    ):
        if uncertainty_aggregation not in ("max", "mean"):
            raise ValueError("uncertainty_aggregation must be 'max' or 'mean'")
        if not 0.0 < abstention_threshold <= 1.0:
            raise ValueError("abstention_threshold must be in (0, 1]")
        self.input_mfs = {"Bad": bad_mf, "Uncertain": uncertain_mf, "Good": good_mf}
        self.abstention_threshold = float(abstention_threshold)
        self.uncertainty_aggregation = uncertainty_aggregation
        self.min_rule_strength = float(min_rule_strength)
        self.rules = tuple(rules)
        self.universes = dict(universes or DEFAULT_UNIVERSES)
        self.limits = dict(DEFAULT_LIMITS, **(limits or {}))
        self.deadband = dict(DEFAULT_DEADBAND, **(deadband or {}))
        self.enable_hotend = enable_hotend
        # Pre-compute output grids / MFs once (was re-built every call in cell 18).
        self._grids = {k: u.grid() for k, u in self.universes.items()}
        self._out_mfs = {
            k: {t: safe_trimf(self._grids[k], *abc) for t, abc in u.terms.items()}
            for k, u in self.universes.items()
        }
        self._validate_rules()

    # ------------------------------------------------------------------
    def _validate_rules(self) -> None:
        for ante, cons in self.rules:
            if len(ante) != 3 or len(cons) != len(OUTPUT_NAMES):
                raise ValueError(f"Malformed rule {ante} -> {cons}")
            for out, term in zip(OUTPUT_NAMES, cons):
                if term not in self.universes[out].terms:
                    raise ValueError(f"Unknown term {term!r} for output {out!r}")

    def fuzzify(self, p: float) -> Dict[str, float]:
        return {name: float(safe_trimf(p, *abc)) for name, abc in self.input_mfs.items()}

    @staticmethod
    def _rule_name(ante) -> str:
        return "".join(t[0] for t in ante)  # e.g. "GBG"

    # ------------------------------------------------------------------
    def evaluate(self, probs: Sequence[float], current_params: Mapping[str, float]) -> FuzzyDecision:
        # 1) validation ------------------------------------------------
        p = np.asarray(probs, dtype=np.float64).reshape(-1)
        if p.size != 3 or not np.all(np.isfinite(p)):
            return FuzzyDecision(
                status=ControlStatus.HOLD_INVALID_INPUT, emit_gcode=False,
                new_params=dict(current_params), reason=f"invalid probabilities: {probs!r}",
            )
        p = np.clip(p, 0.0, 1.0)

        # 2) fuzzification ---------------------------------------------
        mu = {name: self.fuzzify(v) for name, v in zip(INPUT_NAMES, p)}
        unc = {name: mu[name]["Uncertain"] for name in INPUT_NAMES}
        agg = max(unc.values()) if self.uncertainty_aggregation == "max" else float(np.mean(list(unc.values())))
        uncertainty = dict(unc, aggregate=agg)

        # 3) Abstention Gate -------------------------------------------
        if agg > self.abstention_threshold:
            worst = max(unc, key=unc.get)
            return FuzzyDecision(
                status=ControlStatus.HOLD_INSUFFICIENT_EVIDENCE, emit_gcode=False,
                new_params=dict(current_params), uncertainty=uncertainty, memberships=mu,
                reason=(f"mu_Uncertain={agg:.3f} > {self.abstention_threshold:.2f} "
                        f"(worst head: {worst}, p={p[INPUT_NAMES.index(worst)]:.3f})"),
            )

        # 4) inference -------------------------------------------------
        strengths: Dict[str, float] = {}
        aggregated = {k: np.zeros_like(g) for k, g in self._grids.items()}
        for ante, cons in self.rules:
            w = min(mu[n][t] for n, t in zip(INPUT_NAMES, ante))
            strengths[self._rule_name(ante)] = float(w)
            if w <= 0.0:
                continue
            for out, term in zip(OUTPUT_NAMES, cons):
                np.maximum(aggregated[out], np.minimum(w, self._out_mfs[out][term]), out=aggregated[out])

        if max(strengths.values()) < self.min_rule_strength:
            # Not "uncertain" enough for the gate, but no rule is meaningfully active.
            return FuzzyDecision(
                status=ControlStatus.HOLD_INSUFFICIENT_EVIDENCE, emit_gcode=False,
                new_params=dict(current_params), uncertainty=uncertainty, memberships=mu,
                rule_strengths=strengths,
                reason=f"max rule strength {max(strengths.values()):.3f} < {self.min_rule_strength}",
            )

        crisp = {}
        for out, grid in self._grids.items():
            area = aggregated[out].sum()
            crisp[out] = float((grid * aggregated[out]).sum() / area) if area > 1e-12 else 0.0
        if not self.enable_hotend:
            crisp["hotend"] = 0.0

        # 5) safety: clamp absolute targets + deadband --------------------
        cur = {
            "flow": float(current_params.get("flow", 100.0)),
            "speed": float(current_params.get("speed", 100.0)),
            "z": float(current_params.get("z", 0.0)),
            "hotend": float(current_params.get("hotend", 200.0)),
        }
        new_params = dict(current_params)
        applied = {}
        for k in OUTPUT_NAMES:
            lo, hi = self.limits[k]
            target = float(np.clip(cur[k] + crisp[k], lo, hi))
            delta = target - cur[k]
            if abs(delta) < self.deadband[k]:
                delta, target = 0.0, cur[k]
            applied[k] = delta
            new_params[k] = target

        gcode = self._to_gcode(applied, new_params)
        status = ControlStatus.ADJUST if gcode else ControlStatus.NO_ACTION
        return FuzzyDecision(
            status=status, emit_gcode=bool(gcode),
            d_flow=applied["flow"], d_speed=applied["speed"], d_z=applied["z"], d_hotend=applied["hotend"],
            new_params=new_params, gcode=gcode, uncertainty=uncertainty, memberships=mu,
            rule_strengths=strengths,
            reason="dominant rule: " + max(strengths, key=strengths.get),
        )

    # ------------------------------------------------------------------
    def _to_gcode(self, applied: Mapping[str, float], new_params: Mapping[str, float]) -> List[str]:
        cmds: List[str] = []
        if applied["flow"] != 0.0:
            cmds.append(f"M221 S{new_params['flow']:.1f}")
        if applied["speed"] != 0.0:
            cmds.append(f"M220 S{new_params['speed']:.1f}")
        if applied["z"] != 0.0:
            cmds.append(f"M290 Z{applied['z']:+.4f}")  # relative baby-step
        if self.enable_hotend and applied["hotend"] != 0.0:
            cmds.append(f"M104 S{new_params['hotend']:.0f}")
        return cmds
