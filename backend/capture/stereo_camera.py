"""
capture/stereo_camera.py
────────────────────────
Stereo camera capture module.

Handles dual-camera (left/right) frame acquisition via OpenCV VideoCapture.
Frames are acquired in a background thread and made available via a
double-buffered slot so the consumer always receives the *latest* pair
without blocking on I/O.

GPU acceleration point
  ─────────────────────
  Stereo rectification (stereoRectify + initUndistortRectifyMap + remap) is
  performed on-GPU via cv2.cuda.remap when OpenCV is built with CUDA support.
  Falls back to CPU remap silently.

Bottleneck notes
  ─────────────────
  USB 2.0 bandwidth caps synchronised dual-camera at ~15 FPS at 640×480.
  USB 3.0 removes this ceiling.  Hardware-triggered cameras (e.g. FLIR) give
  microsecond synchronisation; USB polling introduces ~16 ms jitter.
"""

import logging
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)


class StereoCamera:
    """
    Wraps two cv2.VideoCapture instances and keeps them synchronised.

    Parameters
    ──────────
    left_id, right_id  : OS device indices (int) or RTSP URL strings.
    width, height      : Requested capture resolution.  Actual resolution is
                         set by the driver and may differ.
    fps                : Requested FPS (driver hint only).
    rectify_maps       : Optional pre-computed (map1L, map2L, map1R, map2R)
                         stereo rectification maps (from cv2.stereoRectify +
                         initUndistortRectifyMap).  Supply these for
                         calibrated stereo.
    use_cuda_remap     : Attempt to use cv2.cuda.remap for GPU rectification.
    """

    def __init__(
        self,
        left_id:      int  = 0,
        right_id:     int  = 1,
        width:        int  = 640,
        height:       int  = 480,
        fps:          int  = 30,
        rectify_maps: Optional[Tuple[np.ndarray, np.ndarray,
                                     np.ndarray, np.ndarray]] = None,
        use_cuda_remap: bool = True,
    ):
        self._left_id  = left_id
        self._right_id = right_id
        self._width    = width
        self._height   = height
        self._fps      = fps

        self._rectify_maps  = rectify_maps
        self._use_cuda_remap = use_cuda_remap and self._cuda_remap_available()

        self._cap_left:  Optional[cv2.VideoCapture] = None
        self._cap_right: Optional[cv2.VideoCapture] = None

        # Double-buffered latest frame pair
        self._latest:  Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._lock     = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread:  Optional[threading.Thread] = None

        # Statistics
        self.dropped_frames = 0
        self.total_frames   = 0

    # ─────────────────────────── lifecycle ────────────────────────────────────

    def start(self) -> None:
        """Open cameras and start the background capture thread."""
        self._cap_left  = self._open_camera(self._left_id,  "left")
        self._cap_right = self._open_camera(self._right_id, "right")

        self._stop_evt.clear()
        self._thread = threading.Thread(
            target=self._grab_loop, name="StereoCapture", daemon=True
        )
        self._thread.start()
        log.info(
            "StereoCamera started: %dx%d @ %d fps  (left=%s, right=%s)",
            self._width, self._height, self._fps,
            self._left_id, self._right_id,
        )

    def stop(self) -> None:
        """Signal the background thread to stop and release resources."""
        self._stop_evt.set()
        if self._thread:
            self._thread.join(timeout=3.0)
        if self._cap_left:
            self._cap_left.release()
        if self._cap_right:
            self._cap_right.release()
        log.info("StereoCamera stopped. dropped=%d / total=%d",
                 self.dropped_frames, self.total_frames)

    # ─────────────────────────── public API ───────────────────────────────────

    def read(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Return the most recently captured (left, right) frame pair.

        Returns (None, None) if no frame has been captured yet.
        Thread-safe; never blocks on camera I/O.
        """
        with self._lock:
            if self._latest is None:
                return None, None
            return self._latest[0].copy(), self._latest[1].copy()

    def is_open(self) -> bool:
        return (
            self._cap_left is not None and self._cap_left.isOpened()
            and self._cap_right is not None and self._cap_right.isOpened()
        )

    # ─────────────────────────── internals ────────────────────────────────────

    def _grab_loop(self) -> None:
        """Background thread: continuously grabs and optionally rectifies frames."""
        while not self._stop_evt.is_set():
            t0 = time.perf_counter()

            # cv2 VideoCapture.grab() is faster than read() because it
            # doesn't decode the frame immediately.  We grab from both
            # cameras first (minimising inter-frame delay) then decode.
            grabbed_l = self._cap_left.grab()
            grabbed_r = self._cap_right.grab()

            if not grabbed_l or not grabbed_r:
                self.dropped_frames += 1
                log.debug("Failed to grab from cameras.")
                time.sleep(0.005)
                continue

            ok_l, frame_l = self._cap_left.retrieve()
            ok_r, frame_r = self._cap_right.retrieve()

            if not ok_l or not ok_r:
                self.dropped_frames += 1
                continue

            # Optional rectification (GPU or CPU)
            if self._rectify_maps is not None:
                frame_l, frame_r = self._rectify(frame_l, frame_r)

            with self._lock:
                self._latest = (frame_l, frame_r)

            self.total_frames += 1

            # Throttle to avoid busy-spinning when camera is slower than thread
            elapsed = time.perf_counter() - t0
            target  = 1.0 / self._fps
            if elapsed < target:
                time.sleep(target - elapsed)

    def _rectify(
        self, left: np.ndarray, right: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply stereo rectification maps (GPU-accelerated when available)."""
        map1l, map2l, map1r, map2r = self._rectify_maps

        if self._use_cuda_remap:
            # Upload frames and maps to GPU, remap, download result
            gpu_l    = cv2.cuda_GpuMat(left)
            gpu_r    = cv2.cuda_GpuMat(right)
            gpu_m1l  = cv2.cuda_GpuMat(map1l)
            gpu_m2l  = cv2.cuda_GpuMat(map2l)
            gpu_m1r  = cv2.cuda_GpuMat(map1r)
            gpu_m2r  = cv2.cuda_GpuMat(map2r)
            rect_l   = cv2.cuda.remap(gpu_l, gpu_m1l, gpu_m2l,
                                      cv2.INTER_LINEAR).download()
            rect_r   = cv2.cuda.remap(gpu_r, gpu_m1r, gpu_m2r,
                                      cv2.INTER_LINEAR).download()
        else:
            rect_l = cv2.remap(left,  map1l, map2l, cv2.INTER_LINEAR)
            rect_r = cv2.remap(right, map1r, map2r, cv2.INTER_LINEAR)

        return rect_l, rect_r

    @staticmethod
    def _open_camera(device_id: int, label: str) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(device_id, cv2.CAP_V4L2)
        if not cap.isOpened():
            # Try without backend hint
            cap = cv2.VideoCapture(device_id)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {label} camera (id={device_id})")

        # Set properties (driver may ignore these)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS,          30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)   # Minimise capture latency

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_f = cap.get(cv2.CAP_PROP_FPS)
        log.info("%s camera: actual resolution %dx%d @ %.1f fps",
                 label, actual_w, actual_h, actual_f)
        return cap

    @staticmethod
    def _cuda_remap_available() -> bool:
        try:
            _ = cv2.cuda_GpuMat
            return cv2.cuda.getCudaEnabledDeviceCount() > 0
        except AttributeError:
            return False
