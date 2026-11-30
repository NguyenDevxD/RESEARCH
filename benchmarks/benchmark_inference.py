"""Latency benchmark: legacy PIL/CPU pipeline vs. fast GPU pipeline (Task 1).

    python benchmarks/benchmark_inference.py --frames 200 [--ckpt model.ckpt] [--compile]

Measures end-to-end time per frame (crop + preprocess + forward + sigmoid +
EMA + fuzzy) with proper CUDA synchronisation, after a warm-up, and checks the
numerical agreement of the probabilities produced by both pipelines.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from closed_loop.ema_filter import ProbabilityEMATemporalFilter
from closed_loop.fast_inference import (
    CAXTON_MEAN,
    CAXTON_STD,
    GPUPreprocessor,
    fast_inference_step,
    prepare_model_for_inference,
)
from closed_loop.fuzzy_controller import MamdaniFuzzyController
from finetune_engine import FineTuneConfig, FineTuner, load_model_for_inference


def legacy_step(frame, model, device, nozzle, crop_size, transform):
    """Reproduces predict.py / simulation.py: PIL + torchvision CPU transforms."""
    import cv2
    from PIL import Image

    cx, cy = nozzle
    d = crop_size // 2
    crop = cv2.cvtColor(frame[cy - d:cy + d, cx - d:cx + d], cv2.COLOR_BGR2RGB)
    x = transform(Image.fromarray(crop)).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
    return torch.sigmoid(logits).cpu().numpy()[0]


def timeit(fn, frames, device, warmup=20):
    for f in frames[:warmup]:
        fn(f)
    if device.type == "cuda":
        torch.cuda.synchronize()
    times = []
    for f in frames:
        t = time.perf_counter()
        fn(f)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t) * 1e3)
    return np.array(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--crop-size", type=int, default=320)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model_for_inference(args.ckpt) if args.ckpt else FineTuner(FineTuneConfig(freeze=False))
    model = model.eval().to(device)
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 256, (args.height, args.width, 3), dtype=np.uint8) for _ in range(min(args.frames, 50))]
    frames = (frames * (args.frames // len(frames) + 1))[: args.frames]
    nozzle = (args.width // 2, args.height // 2)
    print(f"device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}), "
          f"frames={args.frames}, frame={args.width}x{args.height}, crop={args.crop_size}")

    results = {}
    try:
        from torchvision import transforms

        tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                                 transforms.Normalize(CAXTON_MEAN, CAXTON_STD)])
        results["legacy (PIL/CPU)"] = timeit(lambda f: legacy_step(f, model, device, nozzle, args.crop_size, tf), frames, device)
        legacy_probs = np.stack([legacy_step(f, model, device, nozzle, args.crop_size, tf) for f in frames[:20]])
    except ImportError:
        legacy_probs = None
        print("torchvision not installed -> skipping legacy pipeline")

    fast_model = prepare_model_for_inference(model, device, compile_model=args.compile)
    pre = GPUPreprocessor(device, crop_size=args.crop_size)
    ema, fuzzy = ProbabilityEMATemporalFilter(), MamdaniFuzzyController()
    params = {"flow": 100.0, "speed": 100.0, "z": 0.0}
    amp = not args.no_amp

    results["fast (GPU preprocess)"] = timeit(
        lambda f: fast_inference_step(f, fast_model, device, nozzle, preprocessor=pre, use_amp=amp), frames, device)
    results["fast + EMA + fuzzy (full loop)"] = timeit(
        lambda f: fuzzy.evaluate(ema.update(fast_inference_step(f, fast_model, device, nozzle, preprocessor=pre, use_amp=amp)), params),
        frames, device)

    print(f"\n{'pipeline':34s} {'mean':>8s} {'p50':>8s} {'p95':>8s} {'FPS':>7s}")
    for k, t in results.items():
        print(f"{k:34s} {t.mean():8.2f} {np.median(t):8.2f} {np.percentile(t, 95):8.2f} {1e3 / t.mean():7.1f}")
    if "legacy (PIL/CPU)" in results:
        print(f"\nspeed-up (inference only): {results['legacy (PIL/CPU)'].mean() / results['fast (GPU preprocess)'].mean():.2f}x")
    if legacy_probs is not None:
        fast_probs = np.stack([fast_inference_step(f, fast_model, device, nozzle, preprocessor=pre, use_amp=amp) for f in frames[:20]])
        print(f"max |p_fast - p_legacy| over 20 frames: {np.abs(fast_probs - legacy_probs).max():.4f}")


if __name__ == "__main__":
    main()
