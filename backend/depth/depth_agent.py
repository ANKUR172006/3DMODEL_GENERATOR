"""Real-time depth estimation using a pretrained MiDaS model."""

from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class DepthAgent:
    """Loads MiDaS and runs fast depth inference on video frames."""

    def __init__(
        self,
        model_type: str = "MiDaS_small",
        target_latency_ms: float = 40.0,
        use_fp16: bool = True,
    ) -> None:
        """
        Initialize the depth agent.

        Args:
            model_type: MiDaS model variant. "MiDaS_small" is the fastest.
            target_latency_ms: Soft latency target per frame.
            use_fp16: Use half precision on GPU for faster inference.
        """
        self.model_type = model_type
        self.target_latency_ms = target_latency_ms
        self.device = self._select_device()
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")
        self.last_inference_ms: Optional[float] = None

        # Let cuDNN pick the fastest kernel for fixed-size video frames.
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True

        self.model, self.transform = self._load_model()

        # Optional warmup improves the first few frame latencies.
        self.warmup()

    def _select_device(self) -> torch.device:
        """
        Select compute device.
        ROCm appears as CUDA in PyTorch; torch.version.hip helps identify it.
        """
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def _load_model(self):
        """Load pretrained MiDaS model and corresponding transform."""
        try:
            # Load pretrained MiDaS from the official Intel-ISL repository.
            model = torch.hub.load("intel-isl/MiDaS", self.model_type, pretrained=True)
            transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
            transform = (
                transforms.small_transform
                if "small" in self.model_type.lower()
                else transforms.dpt_transform
            )

            # Move model to target device and set inference mode.
            model.to(self.device).eval()

            # Half precision on GPU can significantly improve throughput.
            if self.use_fp16:
                model.half()

            # channels_last often improves conv throughput on modern GPUs.
            if self.device.type == "cuda":
                model = model.to(memory_format=torch.channels_last)

            return model, transform
        except Exception as exc:
            raise RuntimeError(f"Failed to load MiDaS model '{self.model_type}': {exc}") from exc

    def warmup(self, runs: int = 2, size: tuple[int, int, int] = (256, 256, 3)) -> None:
        """Run a few dummy inferences to stabilize kernel/autotune latency."""
        try:
            dummy = np.zeros(size, dtype=np.uint8)
            for _ in range(max(0, runs)):
                _ = self.infer_depth(dummy)
        except Exception:
            # Warmup failures should not prevent module usage.
            pass

    def infer_depth(self, frame: np.ndarray) -> np.ndarray:
        """
        Run MiDaS inference on a frame and return normalized depth map.

        Args:
            frame: Input image as uint8 NumPy array (H, W, 3) in BGR or RGB.

        Returns:
            Normalized depth map in [0.0, 1.0], shape (H, W), dtype float32.
        """
        if frame is None or not isinstance(frame, np.ndarray):
            raise ValueError("Input frame must be a valid NumPy array.")
        if frame.ndim not in (2, 3):
            raise ValueError(f"Invalid frame dimensions: {frame.shape}")
        if frame.size == 0:
            raise ValueError("Input frame is empty.")

        try:
            # Ensure 3-channel image for MiDaS transforms.
            if frame.ndim == 2:
                frame_3ch = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            elif frame.shape[2] == 4:
                frame_3ch = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            else:
                frame_3ch = frame

            # MiDaS transforms expect RGB input.
            rgb = cv2.cvtColor(frame_3ch, cv2.COLOR_BGR2RGB)
            input_tensor = self.transform(rgb).to(self.device, non_blocking=True)

            # Keep tensor memory layout optimized for GPU conv kernels.
            if self.device.type == "cuda":
                input_tensor = input_tensor.contiguous(memory_format=torch.channels_last)

            # Use half precision tensors when enabled.
            if self.use_fp16:
                input_tensor = input_tensor.half()

            start_t = time.perf_counter()

            # Disable autograd for fastest possible inference.
            with torch.inference_mode():
                prediction = self.model(input_tensor)
                prediction = F.interpolate(
                    prediction.unsqueeze(1),
                    size=frame_3ch.shape[:2],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze(1).squeeze(0)

            # Synchronize to measure true GPU kernel completion time.
            if self.device.type == "cuda":
                torch.cuda.synchronize()

            self.last_inference_ms = (time.perf_counter() - start_t) * 1000.0

            # Move result to CPU and convert to float32 NumPy.
            depth = prediction.float().cpu().numpy()

            # Normalize depth to [0, 1] for stable downstream use.
            d_min = float(depth.min())
            d_max = float(depth.max())
            if d_max - d_min < 1e-8:
                return np.zeros_like(depth, dtype=np.float32)

            depth_norm = (depth - d_min) / (d_max - d_min)
            return depth_norm.astype(np.float32, copy=False)
        except Exception as exc:
            raise RuntimeError(f"Depth inference failed: {exc}") from exc

