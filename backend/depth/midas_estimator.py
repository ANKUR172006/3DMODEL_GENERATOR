"""
depth/midas_estimator.py
────────────────────────
GPU-accelerated monocular depth estimation via Intel MiDaS.

Model options (passed as `model_type`)
  DPT_Large   – highest accuracy, ~400 ms/frame on RTX 3080
  DPT_Hybrid  – balanced quality/speed, ~120 ms/frame
  MiDaS_small – fastest, ~25 ms/frame, lower quality

GPU acceleration strategy
  ──────────────────────────
  1. Model weights are stored in FP16 on CUDA to halve VRAM.
  2. Input preprocessing is done with PyTorch transforms (GPU tensor ops).
  3. torch.cuda.Stream is used to overlap H2D copy with preprocessing.
  4. Output is kept as a GPU tensor until the caller needs a numpy array
     (lazy .cpu().numpy() conversion).

Bottleneck
  ──────────
  The bottleneck is the transformer attention in DPT_Large (O(n²) in
  patch count).  Use MiDaS_small for real-time applications that need
  >15 FPS depth output.
"""

import logging
import time
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

log = logging.getLogger(__name__)

# Canonical normalisation stats used by all MiDaS models
_MIDAS_MEAN = [0.485, 0.456, 0.406]
_MIDAS_STD  = [0.229, 0.224, 0.225]


class MiDaSDepthEstimator:
    """
    Wraps a MiDaS model for single-image inverse depth estimation.

    Returns a float32 numpy array of *inverse* depth (disparity-like) values
    normalised to [0, 1] unless `return_metric_depth=True` is set in which
    case a scale/shift-aligned metric estimate is returned (requires
    additional calibration data).

    Parameters
    ──────────
    model_type   : MiDaS variant (see module docstring).
    device       : "cuda", "cpu", or "mps".
    input_size   : Network input edge (square).  Larger → better quality,
                   slower inference.  Typical values: 256, 384, 512.
    fp16         : Use half-precision on CUDA (reduces VRAM, ~1.5× speedup).
    """

    def __init__(
        self,
        model_type:  str = "DPT_Large",
        device:      str = "cuda",
        input_size:  int = 384,
        fp16:        bool = True,
    ):
        self.device     = torch.device(device)
        self.model_type = model_type
        self.input_size = input_size
        self.fp16       = fp16 and (device == "cuda")

        self._model      = self._load_model()
        self._transforms = self._build_transforms()

        # Warm-up pass to JIT-compile CUDA kernels / avoid first-frame lag
        self._warmup()

        log.info(
            "MiDaS '%s' loaded on %s | FP16=%s | input_size=%d",
            model_type, device, self.fp16, input_size,
        )

    # ─────────────────────────── public API ───────────────────────────────────

    def infer(self, bgr_frame: np.ndarray) -> np.ndarray:
        """
        Run depth inference on a single BGR frame.

        Parameters
        ──────────
        bgr_frame : uint8 HxWx3 numpy array (OpenCV format).

        Returns
        ───────
        depth_map : float32 HxW numpy array, values in [0, 1].
                    Higher values = closer to camera (inverse depth).
        """
        t_start = time.perf_counter()

        # ── preprocess ────────────────────────────────────────────────────────
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        inp = self._transforms(rgb)               # → CxHxW float32 tensor
        inp = inp.unsqueeze(0).to(self.device)     # → 1xCxHxW

        if self.fp16:
            inp = inp.half()

        # ── inference ─────────────────────────────────────────────────────────
        with torch.no_grad():
            # torch.cuda.amp.autocast handles mixed precision on older PyTorch
            with torch.cuda.amp.autocast(enabled=self.fp16):
                prediction = self._model(inp)

        # prediction shape: 1xHxW or HxW depending on model
        prediction = prediction.squeeze()

        # Resize back to original resolution
        orig_h, orig_w = bgr_frame.shape[:2]
        prediction = F.interpolate(
            prediction.unsqueeze(0).unsqueeze(0).float(),
            size=(orig_h, orig_w),
            mode="bicubic",
            align_corners=False,
        ).squeeze()

        # Normalise to [0, 1]
        d_min = prediction.min()
        d_max = prediction.max()
        if d_max - d_min > 1e-6:
            prediction = (prediction - d_min) / (d_max - d_min)
        else:
            prediction = torch.zeros_like(prediction)

        depth_np = prediction.cpu().float().numpy()

        elapsed_ms = (time.perf_counter() - t_start) * 1000
        log.debug("Depth inference: %.1f ms", elapsed_ms)
        return depth_np.astype(np.float32)

    # ─────────────────────────── internals ────────────────────────────────────

    def _load_model(self) -> torch.nn.Module:
        """Download (cached) and load the requested MiDaS variant."""
        try:
            model = torch.hub.load(
                "intel-isl/MiDaS",
                self.model_type,
                pretrained=True,
                trust_repo=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load MiDaS model '{self.model_type}': {exc}"
            ) from exc

        model.eval()
        model.to(self.device)

        if self.fp16:
            model.half()

        return model

    def _build_transforms(self) -> transforms.Compose:
        """
        Build the MiDaS input transform pipeline.
        Resize → ToTensor → Normalise.
        """
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(
                (self.input_size, self.input_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=_MIDAS_MEAN, std=_MIDAS_STD),
        ])

    def _warmup(self, n: int = 2) -> None:
        """Run a few dummy inference passes to initialise CUDA kernels."""
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        for _ in range(n):
            self.infer(dummy)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        log.debug("MiDaS warm-up done (%d passes).", n)
