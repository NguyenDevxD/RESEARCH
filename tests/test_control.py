import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from closed_loop.ema_filter import ProbabilityEMATemporalFilter
from closed_loop.fuzzy_controller import ControlStatus, MamdaniFuzzyController

PARAMS = {"flow": 100.0, "speed": 100.0, "z": 0.0, "hotend": 200.0}


class TestEMA(unittest.TestCase):
    def test_cold_start_and_formula(self):
        f = ProbabilityEMATemporalFilter(alpha=0.35)
        np.testing.assert_allclose(f.update([0.9, 0.1, 0.5]), [0.9, 0.1, 0.5], atol=1e-6)
        out = f.update([0.1, 0.9, 0.5])
        np.testing.assert_allclose(out, 0.35 * np.array([0.1, 0.9, 0.5]) + 0.65 * np.array([0.9, 0.1, 0.5]), atol=1e-6)

    def test_alpha_validation(self):
        for bad in (0.0, -0.1, 1.5):
            with self.assertRaises(ValueError):
                ProbabilityEMATemporalFilter(alpha=bad)

    def test_rejects_nan_keeps_state(self):
        f = ProbabilityEMATemporalFilter()
        f.update([0.8, 0.8, 0.8])
        with self.assertRaises(ValueError):
            f.update([np.nan, 0.5, 0.5])
        np.testing.assert_allclose(f.value, [0.8, 0.8, 0.8], atol=1e-6)

    def test_reset(self):
        f = ProbabilityEMATemporalFilter()
        f.update([0.2, 0.2, 0.2])
        f.reset()
        self.assertIsNone(f.value)
        np.testing.assert_allclose(f.update([0.7, 0.7, 0.7]), [0.7] * 3, atol=1e-6)

    def test_reduces_chattering(self):
        """Noisy probabilities around a 'Bad uniformity' state: EMA must cut sign flips."""
        rng = np.random.default_rng(0)
        fuzzy = MamdaniFuzzyController()
        f = ProbabilityEMATemporalFilter(0.35)
        base = np.array([0.30, 0.85, 0.85])
        raw_flips = ema_flips = 0
        prev_raw = prev_ema = 0.0
        for _ in range(300):
            p = np.clip(base + rng.normal(0, 0.18, 3), 0, 1)
            d_raw = fuzzy.evaluate(p, PARAMS).d_flow
            d_ema = fuzzy.evaluate(f.update(p), PARAMS).d_flow
            raw_flips += int(np.sign(d_raw) * np.sign(prev_raw) < 0)
            ema_flips += int(np.sign(d_ema) * np.sign(prev_ema) < 0)
            prev_raw = d_raw if d_raw else prev_raw
            prev_ema = d_ema if d_ema else prev_ema
        self.assertLessEqual(ema_flips, 0.4 * max(raw_flips, 1), (raw_flips, ema_flips))


class TestFuzzy(unittest.TestCase):
    def setUp(self):
        self.fz = MamdaniFuzzyController()

    def test_all_good_no_action(self):
        d = self.fz.evaluate([0.95, 0.95, 0.95], PARAMS)
        self.assertEqual(d.status, ControlStatus.NO_ACTION)
        self.assertEqual(d.gcode, [])

    def test_abstention_gate(self):
        for probs in ([0.5, 0.95, 0.95], [0.95, 0.52, 0.95], [0.5, 0.5, 0.5]):
            d = self.fz.evaluate(probs, PARAMS)
            self.assertEqual(d.status, ControlStatus.HOLD_INSUFFICIENT_EVIDENCE, probs)
            self.assertFalse(d.emit_gcode)
            self.assertEqual(d.gcode, [])
            self.assertEqual(d.deltas, {"d_flow": 0.0, "d_speed": 0.0, "d_z": 0.0, "d_hotend": 0.0})
            self.assertGreater(d.uncertainty["aggregate"], 0.75)

    def test_gate_threshold_configurable(self):
        p = [0.42, 0.95, 0.95]  # mu_Uncertain = 0.6
        self.assertNotEqual(self.fz.evaluate(p, PARAMS).status, ControlStatus.HOLD_INSUFFICIENT_EVIDENCE)
        strict = MamdaniFuzzyController(abstention_threshold=0.5)
        self.assertEqual(strict.evaluate(p, PARAMS).status, ControlStatus.HOLD_INSUFFICIENT_EVIDENCE)

    def test_invalid_input(self):
        self.assertEqual(self.fz.evaluate([np.nan, 1, 1], PARAMS).status, ControlStatus.HOLD_INVALID_INPUT)
        self.assertEqual(self.fz.evaluate([1, 1], PARAMS).status, ControlStatus.HOLD_INVALID_INPUT)

    def test_rule_directions(self):
        cases = {
            (0.1, 0.95, 0.95): dict(flow=-1, speed=+1, z=0),   # over-extrusion
            (0.95, 0.1, 0.95): dict(flow=+1, speed=-1, z=0),   # under-extrusion
            (0.95, 0.95, 0.1): dict(flow=0, speed=0, z=-1),    # poor adhesion -> closer
            (0.1, 0.1, 0.95): dict(flow=+1, speed=0, z=+1),    # nozzle too close
            (0.1, 0.1, 0.1): dict(flow=0, speed=-1, z=0),      # critical: slow down only
        }
        for probs, exp in cases.items():
            d = self.fz.evaluate(probs, PARAMS)
            got = dict(flow=np.sign(d.d_flow), speed=np.sign(d.d_speed), z=np.sign(d.d_z))
            self.assertEqual(got, exp, (probs, d.deltas))
            self.assertEqual(d.status, ControlStatus.ADJUST)

    def test_gcode_and_relative_babystep(self):
        d = self.fz.evaluate([0.95, 0.95, 0.1], {"flow": 100.0, "speed": 100.0, "z": 0.10})
        z_cmd = [c for c in d.gcode if c.startswith("M290")]
        self.assertEqual(len(z_cmd), 1)
        self.assertAlmostEqual(float(z_cmd[0].split("Z")[1]), d.d_z, places=4)
        self.assertAlmostEqual(d.new_params["z"], 0.10 + d.d_z, places=6)
        self.assertFalse(any(c.startswith("M104") for c in d.gcode))  # hotend disabled by default

    def test_clamping(self):
        d = self.fz.evaluate([0.1, 0.95, 0.95], {"flow": 71.0, "speed": 149.5, "z": 0.0})
        self.assertGreaterEqual(d.new_params["flow"], 70.0)
        self.assertLessEqual(d.new_params["speed"], 150.0)
        d2 = self.fz.evaluate([0.1, 0.95, 0.95], {"flow": 70.0, "speed": 150.0, "z": 0.0})
        self.assertEqual(d2.status, ControlStatus.NO_ACTION)  # already at the limits

    def test_hotend_optional(self):
        fz = MamdaniFuzzyController(enable_hotend=True)
        d = fz.evaluate([0.95, 0.95, 0.1], PARAMS)
        self.assertGreater(d.d_hotend, 0)
        self.assertTrue(any(c.startswith("M104") for c in d.gcode))


class TestDeploymentSinks(unittest.TestCase):
    def test_dry_run_sink(self):
        from closed_loop.printer_sinks import DryRunSink

        sink = DryRunSink(verbose=False)
        sink("M221 S97.0")
        self.assertEqual(sink.history, ["M221 S97.0"])

    def test_moonraker_and_octoprint_payloads(self):
        import json
        from unittest.mock import MagicMock, patch
        from closed_loop.printer_sinks import MoonrakerSink, OctoPrintSink

        captured = []

        def fake_urlopen(req, timeout=None):
            captured.append((req.full_url, dict(req.header_items()), json.loads(req.data.decode())))
            resp = MagicMock()
            resp.status = 200
            resp.__enter__.return_value = resp
            return resp

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            MoonrakerSink("http://printer.local:7125")("M290 Z-0.0150")
            OctoPrintSink("http://octopi.local:5000", api_key="SECRET")("M221 S103.0")

        self.assertEqual(captured[0][0], "http://printer.local:7125/printer/gcode/script")
        self.assertEqual(captured[0][2], {"script": "M290 Z-0.0150"})
        self.assertEqual(captured[1][0], "http://octopi.local:5000/api/printer/command")
        self.assertEqual(captured[1][1].get("X-api-key"), "SECRET")
        self.assertEqual(captured[1][2], {"commands": ["M221 S103.0"]})


if __name__ == "__main__":
    unittest.main()
