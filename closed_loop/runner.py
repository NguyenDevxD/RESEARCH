"""Closed-loop runtime: frame -> fast inference -> EMA -> Mamdani (+gate) -> G-code.

Usage (camera)::

    python -m closed_loop.runner --ckpt path/to/model.ckpt --nozzle 691 854 --camera 0 --dry-run

The G-code sink is a plain callable so it can be a serial port writer,
an OctoPrint/Moonraker HTTP client, or simply ``print`` (dry run).
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from closed_loop.ema_filter import ProbabilityEMATemporalFilter
from closed_loop.fast_inference import (
    CAXTON_MEAN,
    CAXTON_STD,
    DEFAULT_CROP_SIZE,
    GPUPreprocessor,
    crop_roi,
    fast_inference_step,
    prepare_model_for_inference,
)
from closed_loop.fuzzy_controller import ControlStatus, FuzzyDecision, MamdaniFuzzyController


@dataclass
class StepResult:
    raw_probs: np.ndarray
    smoothed_probs: np.ndarray
    decision: FuzzyDecision
    sent_gcode: List[str]
    timings_ms: Dict[str, float] = field(default_factory=dict)


class ClosedLoopController:
    """Stateful real-time controller (one instance per printer/camera)."""

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device | str,
        nozzle_coords: Tuple[int, int],
        initial_params: Optional[Dict[str, float]] = None,
        ema_alpha: float = 0.35,
        fuzzy: Optional[MamdaniFuzzyController] = None,
        gcode_sink: Optional[Callable[[str], None]] = None,
        mean: Sequence[float] = CAXTON_MEAN,
        std: Sequence[float] = CAXTON_STD,
        crop_size: int = DEFAULT_CROP_SIZE,
        warmup_frames: int = 3,
        command_cooldown_frames: int = 15,
        reset_ema_after_holds: Optional[int] = 30,
        hold_dump_dir: Optional[str] = None,
    ):
        self.device = torch.device(device)
        self.model = model
        self.nozzle_coords = tuple(nozzle_coords)
        self.params = dict(initial_params or {"flow": 100.0, "speed": 100.0, "z": 0.0, "hotend": 200.0})
        self.ema = ProbabilityEMATemporalFilter(alpha=ema_alpha)
        self.fuzzy = fuzzy or MamdaniFuzzyController()
        self.gcode_sink = gcode_sink
        self.pre = GPUPreprocessor(self.device, mean, std, crop_size)
        self.warmup_frames = warmup_frames            # let the EMA settle before acting
        self.command_cooldown_frames = command_cooldown_frames  # extruder transport delay
        self.reset_ema_after_holds = reset_ema_after_holds
        self.hold_dump_dir = hold_dump_dir           # active-learning buffer (Task 3 input)
        self._frames_since_cmd = 10**9
        self._hold_streak = 0
        self.frame_idx = 0

    def reset(self) -> None:
        self.ema.reset()
        self._hold_streak = 0
        self._frames_since_cmd = 10**9

    def step(self, frame: np.ndarray) -> StepResult:
        t0 = time.perf_counter()
        raw = fast_inference_step(frame, self.model, self.device, self.nozzle_coords, preprocessor=self.pre)
        t1 = time.perf_counter()
        smooth = self.ema.update(raw)
        decision = self.fuzzy.evaluate(smooth, self.params)
        t2 = time.perf_counter()

        self.frame_idx += 1
        self._frames_since_cmd += 1
        sent: List[str] = []

        if decision.status == ControlStatus.HOLD_INSUFFICIENT_EVIDENCE:
            self._hold_streak += 1
            self._dump_hold_frame(frame, raw, decision)
            if self.reset_ema_after_holds and self._hold_streak >= self.reset_ema_after_holds:
                self.ema.reset()
                self._hold_streak = 0
        else:
            self._hold_streak = 0
            can_send = (
                decision.emit_gcode
                and self.ema.num_updates > self.warmup_frames
                and self._frames_since_cmd >= self.command_cooldown_frames
            )
            if can_send:
                for cmd in decision.gcode:
                    if self.gcode_sink is not None:
                        self.gcode_sink(cmd)
                    sent.append(cmd)
                self.params = dict(decision.new_params)  # close the loop
                self._frames_since_cmd = 0

        return StepResult(
            raw_probs=raw, smoothed_probs=smooth, decision=decision, sent_gcode=sent,
            timings_ms={"inference": (t1 - t0) * 1e3, "control": (t2 - t1) * 1e3, "total": (t2 - t0) * 1e3},
        )

    def _dump_hold_frame(self, frame: np.ndarray, raw: np.ndarray, decision: FuzzyDecision) -> None:
        if not self.hold_dump_dir:
            return
        import cv2  # local import: optional dependency for the runtime

        os.makedirs(self.hold_dump_dir, exist_ok=True)
        roi = crop_roi(frame, self.nozzle_coords, self.pre.crop_size)
        name = f"hold_{int(time.time() * 1000)}_{self.frame_idx:06d}_" + "_".join(f"{p:.2f}" for p in raw) + ".jpg"
        cv2.imwrite(os.path.join(self.hold_dump_dir, name), roi)


# ------------------------------------------------------------------------------
class LatestFrameGrabber:
    """Drain cv2.VideoCapture on a daemon thread so step() always sees the newest frame.

    Without this, USB / MJPEG stream buffers queue 3-5 old frames and introduce
    150-300 ms of artificial lag into the closed-loop controller.
    """

    def __init__(self, source: int | str):
        import cv2
        import threading

        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open video source {source!r}")
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._stopped = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stopped:
            ok, f = self._cap.read()
            if ok:
                with self._lock:
                    self._frame = f
            else:
                time.sleep(0.005)

    def read(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def close(self) -> None:
        self._stopped = True
        self._thread.join(timeout=1.0)
        self._cap.release()


def _parse_camera_source(raw: str) -> int | str:
    return int(raw) if raw.isdigit() else raw


def _build_sink_from_args(args) -> Optional[Callable[[str], None]]:
    from closed_loop.printer_sinks import DryRunSink, MoonrakerSink, OctoPrintSink, SerialGCodeSink

    if args.dry_run:
        return DryRunSink(verbose=True)
    if args.moonraker_url:
        return MoonrakerSink(args.moonraker_url, api_key=args.api_key)
    if args.octoprint_url:
        return OctoPrintSink(args.octoprint_url, api_key=args.api_key or "")
    if args.serial_port:
        return SerialGCodeSink(args.serial_port, baudrate=args.baudrate)
    return DryRunSink(verbose=True)


def _main() -> None:  # pragma: no cover - hardware loop
    import cv2

    from finetune_engine import load_model_for_inference

    ap = argparse.ArgumentParser(description="Real-time closed-loop controller")
    ap.add_argument("--ckpt", required=True, help="Path to trained 3-head .ckpt / .pt")
    ap.add_argument("--nozzle", type=int, nargs=2, required=True, metavar=("CX", "CY"))
    ap.add_argument("--camera", default="0",
                    help="USB camera index (e.g. 0) OR stream URL (e.g. http://pi:8081/video.mjpg)")
    ap.add_argument("--crop-size", type=int, default=DEFAULT_CROP_SIZE)
    ap.add_argument("--alpha", type=float, default=0.35)
    ap.add_argument("--abstain", type=float, default=0.75)
    ap.add_argument("--hz", type=float, default=10.0, help="Target control loop frequency (Hz)")
    ap.add_argument("--cooldown-frames", type=int, default=15,
                    help="Minimum frames between consecutive G-code adjustments")
    ap.add_argument("--imagenet-norm", action="store_true",
                    help="Use ImageNet mean/std (if checkpoint was trained in Colab cell 8)")
    ap.add_argument("--hold-dir", default="active_learning/hold_frames")
    # Printer connection options
    ap.add_argument("--dry-run", action="store_true", help="Log G-code only without sending to printer")
    ap.add_argument("--moonraker-url", default=None, help="Klipper/Moonraker URL, e.g. http://192.168.1.50:7125")
    ap.add_argument("--octoprint-url", default=None, help="OctoPrint URL, e.g. http://192.168.1.50:5000")
    ap.add_argument("--api-key", default=None, help="API key for OctoPrint (or Moonraker if auth enabled)")
    ap.add_argument("--serial-port", default=None, help="Direct USB serial port, e.g. COM3 or /dev/ttyUSB0")
    ap.add_argument("--baudrate", type=int, default=115200)
    ap.add_argument("--headless", action="store_true", help="Disable OpenCV GUI window (for SSH / Jetson / RPi)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = prepare_model_for_inference(load_model_for_inference(args.ckpt), device)
    from closed_loop.fast_inference import IMAGENET_MEAN, IMAGENET_STD

    mean, std = (IMAGENET_MEAN, IMAGENET_STD) if args.imagenet_norm else (CAXTON_MEAN, CAXTON_STD)
    sink = _build_sink_from_args(args)
    ctrl = ClosedLoopController(
        model, device, tuple(args.nozzle), ema_alpha=args.alpha,
        fuzzy=MamdaniFuzzyController(abstention_threshold=args.abstain),
        gcode_sink=sink, mean=mean, std=std,
        crop_size=args.crop_size, command_cooldown_frames=args.cooldown_frames,
        hold_dump_dir=args.hold_dir,
    )
    grabber = LatestFrameGrabber(_parse_camera_source(args.camera))
    period = 1.0 / max(args.hz, 0.1)
    try:
        while True:
            t_start = time.perf_counter()
            frame = grabber.read()
            if frame is None:
                time.sleep(0.01)
                continue
            r = ctrl.step(frame)
            print(f"[{ctrl.frame_idx:06d}] {r.decision.status.value:28s} raw={np.round(r.raw_probs, 3)} "
                  f"ema={np.round(r.smoothed_probs, 3)} sent={r.sent_gcode} {r.timings_ms['total']:.1f} ms")
            if not args.headless:
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            elapsed = time.perf_counter() - t_start
            if elapsed < period:
                time.sleep(period - elapsed)
    finally:
        grabber.close()
        if hasattr(sink, "close"):
            sink.close()  # type: ignore[attr-defined]
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":  # pragma: no cover
    _main()
