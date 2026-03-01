"""
config/settings.py
──────────────────
Central configuration dataclass.  All tuneable constants live here so no
magic numbers are scattered across modules.
"""

import argparse
import torch
from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class EngineConfig:
    # ── Camera ────────────────────────────────────────────────────────────────
    LEFT_CAM_ID:   int = 0
    RIGHT_CAM_ID:  int = 1
    FRAME_WIDTH:   int = 640
    FRAME_HEIGHT:  int = 480
    CAMERA_FPS:    int = 30

    # ── Depth estimator ───────────────────────────────────────────────────────
    MIDAS_MODEL:      str   = "DPT_Large"   # DPT_Large | DPT_Hybrid | MiDaS_small
    MIDAS_INPUT_SIZE: int   = 384           # network input edge length (px)
    DEVICE:           str   = "cuda"

    # ── Intrinsics (approximation; replace with calibrated values) ────────────
    # These are reasonable defaults for a 640×480 consumer webcam.
    FOCAL_LENGTH_X: float = 525.0
    FOCAL_LENGTH_Y: float = 525.0
    PRINCIPAL_X:    float = 319.5
    PRINCIPAL_Y:    float = 239.5
    DEPTH_SCALE:    float = 1000.0   # converts depth units → metres
    MAX_DEPTH:      float = 5.0      # metres – clip beyond this

    # ── Mesh reconstruction ───────────────────────────────────────────────────
    MESH_METHOD:          str   = "marching_cubes"  # or "poisson"
    VOXEL_SIZE:           float = 0.02              # metres
    MESH_EVERY_N_FRAMES:  int   = 30                # cadence relative to depth frames

    # ── Output ────────────────────────────────────────────────────────────────
    OUTPUT_DIR: str = "output"

    # ─────────────────────────────────────────────────────────────────────────

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "EngineConfig":
        """Build a config from CLI args, falling back to class defaults."""
        device = args.device
        # Safety: fall back to CPU if CUDA was requested but is unavailable.
        if device == "cuda" and not torch.cuda.is_available():
            import logging
            logging.getLogger("EngineConfig").warning(
                "CUDA requested but not available – falling back to CPU."
            )
            device = "cpu"

        return cls(
            LEFT_CAM_ID=args.left,
            RIGHT_CAM_ID=args.right,
            FRAME_WIDTH=args.width,
            FRAME_HEIGHT=args.height,
            CAMERA_FPS=args.fps,
            MIDAS_MODEL=args.model,
            DEVICE=device,
            MESH_METHOD=args.mesh,
            MESH_EVERY_N_FRAMES=args.mesh_interval,
            OUTPUT_DIR=args.output,
        )
