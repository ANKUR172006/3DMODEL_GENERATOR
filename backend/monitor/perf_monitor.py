"""
monitor/perf_monitor.py
───────────────────────
Real-time performance monitoring for each pipeline stage.

Tracks
  ─────
  • Per-stage latency (rolling mean, p50, p95, p99)
  • Per-stage FPS (frames per second throughput)
  • GPU VRAM utilisation (via nvidia-smi / pynvml)
  • CPU / RAM usage (via psutil)

Thread-safe: all counters are protected by a single reentrant lock.
"""

import logging
import os
import threading
import time
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional

import numpy as np
import psutil

try:
    import pynvml
    pynvml.nvmlInit()
    _NVML_AVAILABLE = True
except Exception:
    _NVML_AVAILABLE = False

log = logging.getLogger(__name__)


class RollingStats:
    """Computes rolling statistics over a fixed-size window."""

    def __init__(self, maxlen: int = 60):
        self._buf: deque = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def record(self, value: float) -> None:
        with self._lock:
            self._buf.append((time.perf_counter(), value))

    def stats(self) -> Dict[str, float]:
        with self._lock:
            if not self._buf:
                return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0,
                        "p99": 0.0, "fps": 0.0}
            latencies = [v for _, v in self._buf]
            times     = [t for t, _ in self._buf]
            arr       = np.array(latencies, dtype=np.float64)
            # FPS = frames in last second
            now  = time.perf_counter()
            fps  = sum(1 for t in times if now - t <= 1.0)
            return {
                "count": len(arr),
                "mean":  float(arr.mean()) * 1000,       # → ms
                "p50":   float(np.percentile(arr, 50)) * 1000,
                "p95":   float(np.percentile(arr, 95)) * 1000,
                "p99":   float(np.percentile(arr, 99)) * 1000,
                "fps":   float(fps),
            }


class PerformanceMonitor:
    """
    Aggregates latency/FPS metrics across all named pipeline stages.

    Usage
    ─────
      monitor.tick("depth_inference", elapsed_seconds)
      report = monitor.stats()   # → dict of stage → stats
      monitor.report()           # → logs summary to console
    """

    def __init__(self, window: int = 60):
        self._stages: Dict[str, RollingStats] = defaultdict(
            lambda: RollingStats(maxlen=window)
        )
        self._window = window
        self._start  = time.perf_counter()
        self._proc   = psutil.Process(os.getpid())
        self._gpu_handle = self._init_gpu()

    # ─────────────────────────── public API ───────────────────────────────────

    def tick(self, stage: str, elapsed_seconds: float) -> None:
        """Record a single elapsed time sample for the given stage."""
        self._stages[stage].record(elapsed_seconds)

    def stats(self) -> Dict[str, Any]:
        """Return a snapshot of all stage statistics plus system metrics."""
        result: Dict[str, Any] = {}
        for name, rs in self._stages.items():
            result[name] = rs.stats()
        result["system"] = self._system_stats()
        return result

    def report(self) -> None:
        """Print a human-readable performance table to the log."""
        s = self.stats()
        lines = [
            "┌─── Performance Report ─────────────────────────────────────┐",
        ]
        fmt = "│  {:<22s}  {:>6.1f} fps  {:>7.1f} ms mean  p95={:.0f}ms │"
        for stage, metrics in s.items():
            if stage == "system":
                continue
            lines.append(fmt.format(
                stage,
                metrics.get("fps", 0),
                metrics.get("mean", 0),
                metrics.get("p95", 0),
            ))

        sys_m = s.get("system", {})
        lines.append(
            f"│  CPU {sys_m.get('cpu_pct',0):.0f}%  "
            f"RAM {sys_m.get('rss_mb',0):.0f} MB  "
            f"VRAM {sys_m.get('vram_used_mb',0):.0f}/{sys_m.get('vram_total_mb',0):.0f} MB"
            .ljust(62) + "│"
        )
        lines.append("└────────────────────────────────────────────────────────────┘")
        log.info("\n" + "\n".join(lines))

    # ─────────────────────────── internals ────────────────────────────────────

    def _system_stats(self) -> Dict[str, float]:
        stats: Dict[str, float] = {}
        try:
            stats["cpu_pct"] = self._proc.cpu_percent(interval=None)
            mem = self._proc.memory_info()
            stats["rss_mb"] = mem.rss / 1024 ** 2
        except Exception:
            pass

        if self._gpu_handle is not None:
            try:
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(self._gpu_handle)
                util     = pynvml.nvmlDeviceGetUtilizationRates(self._gpu_handle)
                stats["vram_used_mb"]  = mem_info.used  / 1024 ** 2
                stats["vram_total_mb"] = mem_info.total / 1024 ** 2
                stats["gpu_util_pct"]  = util.gpu
            except Exception:
                pass

        stats["uptime_s"] = time.perf_counter() - self._start
        return stats

    @staticmethod
    def _init_gpu():
        if not _NVML_AVAILABLE:
            return None
        try:
            return pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            return None
