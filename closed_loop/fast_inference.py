"""Task 1 - Inference bottleneck optimisation.

Replaces the legacy ``PIL.Image.fromarray -> transforms.Resize -> ToTensor ->
Normalize`` CPU chain (see ``predict.py`` / ``simulation.py`` / Colab cell 18)
with:

1. NumPy slicing of the nozzle ROI directly from the camera frame (no PIL,
   zero-copy view when the ROI is fully inside the frame).
2. A single uint8 host->device copy (4x less PCIe traffic than float32),
   through a reusable pinned buffer when running on CUDA.
3. BGR->RGB, /255, resize and ``torchvision.transforms.Normalize`` executed on
   the GPU.
4. One forward pass under ``torch.inference_mode`` + autocast, returning the 3
   sigmoid probabilities ``[uniformity, continuity, adhesion]`` as a 1-D
   ``np.float32`` array on the CPU.

Geometry matches ``data/dataset.py``: a square window of ``crop_size`` pixels
centred on the nozzle tip (zero padding outside the frame, like ``PIL.crop``),
then resized to ``input_size`` (224).
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:  # torchvision is always present on Colab; keep a tiny fallback for minimal envs.
    from torchvision.transforms import Normalize as _TVNormalize
except Exception:  # pragma: no cover - exercised only without torchvision
    _TVNormalize = None


# Normalisation constants -------------------------------------------------------
# IMPORTANT: use the SAME statistics the checkpoint was trained with.
#   * train.py / predict.py (repo)  -> CAXTON_MEAN / CAXTON_STD (train_config.py)
#   * Colab cell 8 (CSVImageDataset) -> IMAGENET_MEAN / IMAGENET_STD
CAXTON_MEAN: Tuple[float, float, float] = (0.288, 0.266, 0.137)
CAXTON_STD: Tuple[float, float, float] = (0.196, 0.194, 0.173)
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

DEFAULT_CROP_SIZE = 320  # ParametersDataModule default image_dim=(320, 320)
DEFAULT_INPUT_SIZE = 224
HEAD_NAMES = ("uniformity", "continuity", "adhesion")


class _TensorNormalize(torch.nn.Module):
    """Drop-in equivalent of ``torchvision.transforms.Normalize`` for tensors."""

    def __init__(self, mean: Sequence[float], std: Sequence[float]):
        super().__init__()
        self.mean = tuple(float(m) for m in mean)
        self.std = tuple(float(s) for s in std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = torch.as_tensor(self.mean, dtype=x.dtype, device=x.device).view(-1, 1, 1)
        std = torch.as_tensor(self.std, dtype=x.dtype, device=x.device).view(-1, 1, 1)
        return (x - mean) / std


def _make_normalize(mean: Sequence[float], std: Sequence[float]) -> torch.nn.Module:
    if _TVNormalize is not None:
        return _TVNormalize(mean=list(mean), std=list(std))
    return _TensorNormalize(mean, std)


# ROI cropping (CPU, NumPy only) -------------------------------------------------
def crop_roi(
    frame: np.ndarray,
    nozzle_coords: Tuple[int, int],
    crop_size: int = DEFAULT_CROP_SIZE,
    pad_value: int = 0,
) -> np.ndarray:
    """Return a ``crop_size x crop_size x C`` window centred on ``nozzle_coords``.

    * Fully-inside ROI -> zero-copy NumPy view.
    * ROI crossing the border -> constant padding (default 0 = black, identical
      to ``PIL.Image.crop`` used by ``ParametersDataset`` during training).
    """
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3:
        raise ValueError("frame must be an HxWxC numpy array (got %r)" % (type(frame),))
    if crop_size <= 0:
        raise ValueError("crop_size must be > 0")

    h, w = frame.shape[:2]
    cx, cy = int(round(nozzle_coords[0])), int(round(nozzle_coords[1]))
    half = crop_size // 2
    x1, y1 = cx - half, cy - half
    x2, y2 = x1 + crop_size, y1 + crop_size

    if x1 >= 0 and y1 >= 0 and x2 <= w and y2 <= h:
        return frame[y1:y2, x1:x2]

    ix1, iy1 = max(x1, 0), max(y1, 0)
    ix2, iy2 = min(x2, w), min(y2, h)
    if ix1 >= ix2 or iy1 >= iy2:
        raise ValueError(
            f"nozzle_coords={nozzle_coords} puts the {crop_size}px ROI completely "
            f"outside the {w}x{h} frame"
        )
    out = np.full((crop_size, crop_size, frame.shape[2]), pad_value, dtype=frame.dtype)
    out[iy1 - y1 : iy2 - y1, ix1 - x1 : ix2 - x1] = frame[iy1:iy2, ix1:ix2]
    return out


# GPU preprocessing ------------------------------------------------------------
class GPUPreprocessor:
    """Stateful preprocessor: crop on CPU (NumPy), everything else on ``device``."""

    def __init__(
        self,
        device: torch.device | str,
        mean: Sequence[float] = CAXTON_MEAN,
        std: Sequence[float] = CAXTON_STD,
        crop_size: int = DEFAULT_CROP_SIZE,
        input_size: int = DEFAULT_INPUT_SIZE,
        color_order: str = "BGR",
        pad_value: int = 0,
        antialias: bool = True,
        channels_last: bool = False,
    ):
        if color_order not in ("BGR", "RGB"):
            raise ValueError("color_order must be 'BGR' (OpenCV) or 'RGB'")
        self.device = torch.device(device)
        self.mean, self.std = tuple(mean), tuple(std)
        self.crop_size = int(crop_size)
        self.input_size = int(input_size)
        self.color_order = color_order
        self.pad_value = pad_value
        self.antialias = antialias
        self.channels_last = channels_last
        # torchvision.transforms.Normalize works on tensors of any device -> runs on GPU.
        self.normalize = _make_normalize(self.mean, self.std)
        self._use_pinned = self.device.type == "cuda"
        self._pinned: Optional[torch.Tensor] = None
        self._copy_done = None  # torch.cuda.Event guarding pinned-buffer reuse

    def _host_to_device(self, roi: np.ndarray) -> torch.Tensor:
        roi = np.ascontiguousarray(roi)  # no-op if already contiguous
        src = torch.from_numpy(roi)
        if not self._use_pinned:
            return src.to(self.device)
        if self._copy_done is not None:
            # The previous async H2D copy must finish before the pinned buffer
            # is overwritten (normally already done: probs.cpu() synchronises).
            self._copy_done.synchronize()
        if self._pinned is None or self._pinned.shape != src.shape:
            self._pinned = torch.empty(src.shape, dtype=torch.uint8).pin_memory()
        self._pinned.copy_(src)
        x = self._pinned.to(self.device, non_blocking=True)
        if self._copy_done is None:
            self._copy_done = torch.cuda.Event()
        self._copy_done.record()
        return x

    def to_tensor(self, roi: np.ndarray) -> torch.Tensor:
        """uint8 HxWx3 ROI -> normalised float tensor (1, 3, S, S) on device."""
        if roi.dtype != np.uint8:
            raise ValueError("ROI must be uint8 (raw camera frame)")
        x = self._host_to_device(roi)  # (H, W, 3) uint8 on device
        x = x.permute(2, 0, 1).unsqueeze(0).float().div_(255.0)  # (1, 3, H, W)
        if self.color_order == "BGR":
            x = x.flip(1)  # BGR -> RGB on GPU
        if x.shape[-1] != self.input_size or x.shape[-2] != self.input_size:
            x = F.interpolate(
                x,
                size=(self.input_size, self.input_size),
                mode="bilinear",
                align_corners=False,
                antialias=self.antialias,
            )
        x = self.normalize(x)
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        return x

    def __call__(self, frame: np.ndarray, nozzle_coords: Tuple[int, int]) -> torch.Tensor:
        roi = crop_roi(frame, nozzle_coords, self.crop_size, self.pad_value)
        return self.to_tensor(roi)


# Model helpers ------------------------------------------------------------------
def _set_retrieve_flags(model: torch.nn.Module, layers: bool, masks: bool) -> None:
    """Toggle mask/layer retrieval on the backbone AND its attention modules.

    ResidualAttentionModel_56 passes ``retrieve_mask`` to its attention modules
    at construction time only, so flipping ``attention_model.retrieve_masks``
    alone (as Colab cell 18 does) breaks the tuple unpacking.
    """
    backbone = getattr(model, "attention_model", model)
    if hasattr(backbone, "retrieve_layers"):
        backbone.retrieve_layers = layers
    if hasattr(backbone, "retrieve_masks"):
        backbone.retrieve_masks = masks
    for name in ("attention_module1", "attention_module2", "attention_module3"):
        mod = getattr(backbone, name, None)
        if mod is not None and hasattr(mod, "retrieve_mask"):
            mod.retrieve_mask = masks


def prepare_model_for_inference(
    model: torch.nn.Module,
    device: torch.device | str,
    channels_last: bool = False,
    compile_model: bool = False,
    warmup_iters: int = 5,
    input_size: int = DEFAULT_INPUT_SIZE,
) -> torch.nn.Module:
    """eval() + to(device) + disable mask retrieval + optional compile & warm-up."""
    device = torch.device(device)
    _set_retrieve_flags(model, layers=False, masks=False)
    model = model.to(device).eval()
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True  # fixed (1, 3, 224, 224) input
    if compile_model and hasattr(torch, "compile"):
        model = torch.compile(model, mode="reduce-overhead")
    if warmup_iters > 0:
        dummy = torch.zeros(1, 3, input_size, input_size, device=device)
        if channels_last:
            dummy = dummy.contiguous(memory_format=torch.channels_last)
        with torch.inference_mode(), _autocast(device, True):
            for _ in range(warmup_iters):
                model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    return model


def _autocast(device: torch.device, enabled: bool, dtype: Optional[torch.dtype] = None):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=dtype or torch.float16, enabled=enabled)
    # CPU autocast (bf16) gives little benefit for this net; keep fp32 on CPU.
    return torch.autocast("cpu", enabled=False)


def forward_with_masks(model: torch.nn.Module, x: torch.Tensor):
    """XAI/debug mode: ONE forward pass returning (logits, attention_masks).

    Replaces the double forward pass of Colab cell 18. Works with
    ``ParametersClassifier`` / ``FineTuner`` (``attention_model`` + ``fc_*`` heads).
    """
    backbone = model.attention_model
    heads = [model.fc_uniformity, model.fc_continuity, model.fc_adhesion]
    _set_retrieve_flags(model, layers=False, masks=True)
    try:
        with torch.inference_mode():
            features, masks = backbone(x)
            logits = torch.cat([h(features) for h in heads], dim=1)
    finally:
        _set_retrieve_flags(model, layers=False, masks=False)
    return logits, masks


# Public API (Task 1) ------------------------------------------------------------
_PREPROCESSOR_CACHE: Dict[tuple, GPUPreprocessor] = {}


def get_preprocessor(
    device: torch.device | str,
    mean: Sequence[float] = CAXTON_MEAN,
    std: Sequence[float] = CAXTON_STD,
    crop_size: int = DEFAULT_CROP_SIZE,
    input_size: int = DEFAULT_INPUT_SIZE,
    color_order: str = "BGR",
) -> GPUPreprocessor:
    key = (str(torch.device(device)), tuple(mean), tuple(std), crop_size, input_size, color_order)
    pre = _PREPROCESSOR_CACHE.get(key)
    if pre is None:
        pre = GPUPreprocessor(device, mean, std, crop_size, input_size, color_order)
        _PREPROCESSOR_CACHE[key] = pre
    return pre


def fast_inference_step(
    frame: np.ndarray,
    model: torch.nn.Module,
    device: torch.device | str,
    nozzle_coords: Tuple[int, int],
    *,
    preprocessor: Optional[GPUPreprocessor] = None,
    mean: Sequence[float] = CAXTON_MEAN,
    std: Sequence[float] = CAXTON_STD,
    crop_size: int = DEFAULT_CROP_SIZE,
    color_order: str = "BGR",
    use_amp: bool = True,
    amp_dtype: Optional[torch.dtype] = None,
    num_outputs: int = 3,
) -> np.ndarray:
    """Camera frame -> 3 sigmoid probabilities ``[uniformity, continuity, adhesion]``.

    Parameters
    ----------
    frame : np.ndarray
        Raw ``H x W x 3`` uint8 frame (BGR as returned by ``cv2.VideoCapture``).
    model : nn.Module
        ``ParametersClassifier`` / ``FineTuner`` returning ``(1, 3)`` logits.
        Call :func:`prepare_model_for_inference` once beforehand.
    device : torch.device | str
    nozzle_coords : (cx, cy)
        Nozzle tip pixel coordinates in ``frame``.

    Returns
    -------
    np.ndarray
        ``float32`` array of shape ``(3,)`` on the CPU, values in ``[0, 1]``.
    """
    device = torch.device(device)
    pre = preprocessor or get_preprocessor(device, mean, std, crop_size, DEFAULT_INPUT_SIZE, color_order)
    x = pre(frame, nozzle_coords)

    with torch.inference_mode(), _autocast(device, use_amp, amp_dtype):
        out = model(x)
    if isinstance(out, (tuple, list)):
        out = out[0]
    probs = torch.sigmoid(out.float()).reshape(-1)
    if probs.numel() != num_outputs:
        raise RuntimeError(f"Expected {num_outputs} outputs, model returned {probs.numel()}")
    return probs.cpu().numpy().astype(np.float32, copy=False)  # .cpu() synchronises
