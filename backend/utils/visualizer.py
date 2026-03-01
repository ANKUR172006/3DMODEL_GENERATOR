"""
utils/visualizer.py
────────────────────
Depth map colouration and HUD composition for the real-time display panel.

Composes a 2×2 display panel:
  ┌──────────────┬──────────────┐
  │  Left frame  │ Right frame  │
  ├──────────────┼──────────────┤
  │  Depth heat  │  HUD / stats │
  └──────────────┴──────────────┘
"""

import logging
import time
from typing import Any, Dict, Optional

import cv2
import numpy as np

log = logging.getLogger(__name__)


class DepthVisualizer:
    """
    Renders depth maps and HUD overlays.

    Parameters
    ──────────
    colormap : cv2 colormap constant (e.g. cv2.COLORMAP_MAGMA,
               cv2.COLORMAP_TURBO, cv2.COLORMAP_JET).
    """

    def __init__(self, colormap: int = cv2.COLORMAP_MAGMA):
        self.colormap = colormap

    # ─────────────────────────── public API ───────────────────────────────────

    def colorize(self, depth: Optional[np.ndarray]) -> np.ndarray:
        """
        Map a float32 depth array in [0,1] to a colour image.

        Returns a uint8 BGR image of the same spatial dimensions as `depth`.
        Returns a black image if depth is None.
        """
        if depth is None:
            return np.zeros((480, 640, 3), dtype=np.uint8)

        # Normalise to [0,255]
        d_min, d_max = depth.min(), depth.max()
        if d_max - d_min > 1e-6:
            norm = ((depth - d_min) / (d_max - d_min) * 255).astype(np.uint8)
        else:
            norm = np.zeros_like(depth, dtype=np.uint8)

        return cv2.applyColorMap(norm, self.colormap)

    def compose_panel(
        self,
        left:   np.ndarray,
        right:  np.ndarray,
        depth:  np.ndarray,
        stats:  Dict[str, Any],
        target_w: int = 640,
        target_h: int = 480,
    ) -> np.ndarray:
        """
        Compose a 2×2 display panel from camera frames, depth, and stats HUD.

        Parameters
        ──────────
        left, right  : BGR uint8 frames from left/right cameras.
        depth        : Colourized BGR depth image.
        stats        : Dict from PerformanceMonitor.stats().
        target_w/h   : Size of each individual sub-panel (final panel is 2× each).

        Returns
        ───────
        BGR uint8 image of size (2*target_h, 2*target_w).
        """
        def _resize(img):
            return cv2.resize(img, (target_w, target_h))

        top_row    = np.hstack([_resize(left), _resize(right)])
        depth_vis  = _resize(depth)
        hud        = self._render_hud(stats, target_w, target_h)
        bottom_row = np.hstack([depth_vis, hud])

        panel = np.vstack([top_row, bottom_row])

        # Thin border between panels
        panel[target_h, :] = 255
        panel[:, target_w] = 255

        # Watermark
        cv2.putText(
            panel,
            "GPU 3D Reconstruction Engine",
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
            (200, 200, 200), 1, cv2.LINE_AA,
        )
        return panel

    # ─────────────────────────── internals ────────────────────────────────────

    def _render_hud(
        self,
        stats:    Dict[str, Any],
        width:    int,
        height:   int,
        bg_color: tuple = (20, 20, 20),
    ) -> np.ndarray:
        """Render a text-only HUD canvas from the stats dictionary."""
        canvas = np.full((height, width, 3), bg_color, dtype=np.uint8)

        y     = 30
        step  = 24
        font  = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.52
        white = (230, 230, 230)
        green = (80, 220, 80)
        cyan  = (200, 220, 80)

        def _line(text, color=white):
            nonlocal y
            cv2.putText(canvas, text, (12, y), font, scale, color, 1, cv2.LINE_AA)
            y += step

        _line("── Stage Latency ──", cyan)
        for stage, m in stats.items():
            if stage == "system" or not isinstance(m, dict):
                continue
            fps   = m.get("fps",  0.0)
            mean  = m.get("mean", 0.0)
            p95   = m.get("p95",  0.0)
            _line(f"{stage[:18]:<18}  {fps:5.1f} fps", green)
            _line(f"  mean={mean:.0f}ms  p95={p95:.0f}ms")

        sys_m = stats.get("system", {})
        if sys_m:
            _line("── System ──", cyan)
            _line(f"CPU  {sys_m.get('cpu_pct',0):.0f}%   "
                  f"RAM {sys_m.get('rss_mb',0):.0f} MB")
            vram_used  = sys_m.get("vram_used_mb",  0)
            vram_total = sys_m.get("vram_total_mb", 0)
            gpu_util   = sys_m.get("gpu_util_pct",  0)
            if vram_total > 0:
                _line(f"GPU  {gpu_util:.0f}%   VRAM {vram_used:.0f}/{vram_total:.0f} MB")

        _line(f"Uptime: {sys_m.get('uptime_s', 0):.0f}s")
        _line("Press 'q' to quit | 's' snapshot", (160, 160, 160))

        return canvas
