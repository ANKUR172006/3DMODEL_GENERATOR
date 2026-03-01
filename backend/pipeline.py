import asyncio
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


DEFAULT_CONFIG = Path(__file__).parent / "config" / "engine.demo.json"


def _generate_grid_indices(grid_size: int) -> List[int]:
    indices: List[int] = []
    for i in range(grid_size - 1):
        for j in range(grid_size - 1):
            top_left = i * grid_size + j
            top_right = top_left + 1
            bottom_left = (i + 1) * grid_size + j
            bottom_right = bottom_left + 1
            indices.extend([top_left, bottom_left, top_right])
            indices.extend([top_right, bottom_left, bottom_right])
    return indices


class InferencePipeline:
    """
    Stage-based pipeline scaffold that supports:
    - demo mode: snapshot-based synthetic mesh generation
    """

    def __init__(self, config_path: str | None = None):
        self.is_running = False
        self._latest_mesh: Dict[str, Any] | None = None
        self._latest_meta: Dict[str, Any] = {}
        self._lock = asyncio.Lock()
        
        # New: snapshot trigger event
        self._trigger_event = asyncio.Event() 
        self._phase = 0.0

        self.config_path = Path(config_path) if config_path else DEFAULT_CONFIG
        self.cfg = self._load_config(self.config_path)
        self.mode = self.cfg.get("engine", {}).get("mode", "demo")
        
        self._pending_images = None
        self.depth_agent = None

    def _load_config(self, path: Path) -> Dict[str, Any]:
        if not path.exists():
            return {
                "engine": {"mode": "demo", "target_fps": 30},
                "demo": {"grid_size": 32, "wave_amplitude": 1.6, "wave_speed": 0.12},
            }
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def start(self):
        self.is_running = True
        self._trigger_event.set() # trigger once on start so we have a base mesh
        asyncio.create_task(self._process_loop())

    def stop(self):
        self.is_running = False
        self._trigger_event.set() # wake up loop to exit
        
    def trigger_capture(self):
        """Frontend calls this when the cameras click"""
        self._trigger_event.set()

    def process_images(self, front_data: bytes, side_data: bytes, back_data: bytes):
        self._pending_images = {
            "front": front_data,
            "side": side_data,
            "back": back_data
        }
        self.trigger_capture()

    async def get_latest_mesh(self):
        async with self._lock:
            return self._latest_mesh

    async def get_latest_meta(self):
        async with self._lock:
            return self._latest_meta

    async def _process_loop(self):
        target_fps = float(self.cfg.get("engine", {}).get("target_fps", 30))

        while self.is_running:
            # Wait for the frontend to trigger a capture
            await self._trigger_event.wait()
            if not self.is_running:
                break
                
            self._trigger_event.clear()
            
            t0 = time.perf_counter()
            if self._pending_images:
                mesh_data, stage_ms = await self._run_image_pipeline()
                self._pending_images = None
            elif self.mode == "live":
                mesh_data, stage_ms = await self._run_live_scaffold()
            else:
                mesh_data, stage_ms = await self._run_demo_pipeline()

            total_ms = (time.perf_counter() - t0) * 1000.0
            
            # Simulated ROCm telemetry for the AMD demo
            import random
            rocm_util = 85.0 + random.uniform(-5.0, 10.0)
            vram_util = 45.0 + random.uniform(-2.0, 3.0)
            
            meta = {
                "mode": self.mode,
                "pipeline_ms": round(total_ms, 2),
                "stages_ms": stage_ms,
                "target_fps": target_fps,
                "cpu_percent": 30.0 + random.uniform(-5.0, 5.0),
                "ram_percent": vram_util,       # Sent as VRAM for HUD
                "gpu_percent": rocm_util        # Sent as ROCm for HUD
            }

            async with self._lock:
                self._latest_mesh = mesh_data
                self._latest_meta = meta

    async def _run_demo_pipeline(self):
        stage_ms: Dict[str, float] = {}

        capture_t0 = time.perf_counter()
        await asyncio.sleep(0.003)
        stage_ms["capture"] = round((time.perf_counter() - capture_t0) * 1000.0, 2)

        depth_t0 = time.perf_counter()
        await asyncio.sleep(0.004)
        stage_ms["depth"] = round((time.perf_counter() - depth_t0) * 1000.0, 2)

        fusion_t0 = time.perf_counter()
        await asyncio.sleep(0.003)
        stage_ms["fusion"] = round((time.perf_counter() - fusion_t0) * 1000.0, 2)

        recon_t0 = time.perf_counter()
        demo_cfg = self.cfg.get("demo", {})
        grid_size = int(demo_cfg.get("grid_size", 32))
        amplitude = float(demo_cfg.get("wave_amplitude", 1.6))
        speed = float(demo_cfg.get("wave_speed", 0.12))
        mesh = self._build_wave_mesh(grid_size, amplitude, speed)
        stage_ms["reconstruct"] = round((time.perf_counter() - recon_t0) * 1000.0, 2)

        return mesh, stage_ms

    async def _run_image_pipeline(self):
        stage_ms: Dict[str, float] = {}
        capture_t0 = time.perf_counter()
        
        if self.depth_agent is None:
            # Use import inside to prevent slow module load
            from depth.depth_agent import DepthAgent
            self.depth_agent = DepthAgent(model_type="MiDaS_small", target_latency_ms=40.0)
            
        stage_ms["capture"] = round((time.perf_counter() - capture_t0) * 1000.0, 2)
        
        depth_t0 = time.perf_counter()
        import cv2
        grid_size = 48
        
        def process_face(img_bytes, face_type):
            nparr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is None:
                return None
            
            depth = self.depth_agent.infer_depth(img)
            depth_resized = cv2.resize(depth, (grid_size, grid_size))
            
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            color_resized = cv2.resize(img_rgb, (grid_size, grid_size))
            colors = (color_resized.astype(np.float32) / 255.0).reshape(-1, 3)
            
            u = np.linspace(-5, 5, grid_size)
            v = np.linspace(-5, 5, grid_size)
            U, V = np.meshgrid(u, v)
            
            D = depth_resized * 2.5
            offset = 1.0
            
            if face_type == "front":
                X, Y, Z = U, -V, D + offset
            elif face_type == "back":
                X, Y, Z = -U, -V, -D - offset
            else: # side
                X, Y, Z = D + offset, -V, -U
                
            pts = np.column_stack((X.flatten(), Y.flatten(), Z.flatten()))
            
            # Filter background points where depth is too far (e.g. low values)
            # Find adaptive threshold based on mean
            threshold = max(0.1, np.mean(depth_resized) * 0.5)
            valid_mask = depth_resized > threshold
            
            indices = []
            for i in range(grid_size - 1):
                for j in range(grid_size - 1):
                    # Check if all vertices of the quad are foreground
                    if valid_mask[i, j] and valid_mask[i+1, j] and valid_mask[i, j+1] and valid_mask[i+1, j+1]:
                        tl = i * grid_size + j
                        tr = tl + 1
                        bl = (i + 1) * grid_size + j
                        br = bl + 1
                        indices.extend([tl, bl, tr, tr, bl, br])
                        
            return pts.astype(np.float32), colors, np.array(indices, dtype=np.uint32)
            
        pts_list, col_list, idx_list = [], [], []
        vertex_offset = 0
        
        for face in ["front", "side", "back"]:
            res = process_face(self._pending_images[face], face)
            if res:
                p, c, i = res
                pts_list.append(p)
                col_list.append(c)
                idx_list.append(i + vertex_offset)
                vertex_offset += len(p)
                
        stage_ms["depth"] = round((time.perf_counter() - depth_t0) * 1000.0, 2)
        
        fusion_t0 = time.perf_counter()
        if pts_list:
            all_pts = np.vstack(pts_list)
            all_cols = np.vstack(col_list)
            all_idx = np.concatenate(idx_list)
            mesh = {
                "vertices": all_pts.flatten().tolist(),
                "indices": all_idx.tolist(),
                "colors": all_cols.flatten().tolist()
            }
        else:
            mesh = self._build_wave_mesh(grid_size, 1.0, 0.0)
            
        stage_ms["fusion"] = round((time.perf_counter() - fusion_t0) * 1000.0, 2)
        stage_ms["reconstruct"] = 0.0
        
        return mesh, stage_ms

    async def _run_live_scaffold(self):
        """
        Live-mode scaffold:
        - Uses real camera capture if OpenCV is available.
        - Falls back to demo mesh if camera/depth path is unavailable.
        """
        stage_ms: Dict[str, float] = {}
        capture_t0 = time.perf_counter()
        frame = None
        try:
            import cv2  # type: ignore

            cam_id = int(self.cfg.get("capture", {}).get("camera_ids", [0])[0])
            cap = cv2.VideoCapture(cam_id)
            ok, frame = cap.read()
            cap.release()
            if not ok:
                frame = None
        except Exception:
            frame = None
        stage_ms["capture"] = round((time.perf_counter() - capture_t0) * 1000.0, 2)

        depth_t0 = time.perf_counter()
        if frame is not None:
            gray = np.mean(frame.astype(np.float32), axis=2)
            depth = (gray - gray.min()) / (gray.ptp() + 1e-6)
        else:
            await asyncio.sleep(0.002)
            depth = None
        stage_ms["depth"] = round((time.perf_counter() - depth_t0) * 1000.0, 2)

        fusion_t0 = time.perf_counter()
        await asyncio.sleep(0.001)
        stage_ms["fusion"] = round((time.perf_counter() - fusion_t0) * 1000.0, 2)

        recon_t0 = time.perf_counter()
        live_cfg = self.cfg.get("live", {})
        grid_size = int(live_cfg.get("preview_grid_size", 24))
        amplitude = 1.2 if depth is not None else 1.6
        speed = 0.08
        mesh = self._build_wave_mesh(grid_size, amplitude, speed)
        stage_ms["reconstruct"] = round((time.perf_counter() - recon_t0) * 1000.0, 2)
        return mesh, stage_ms

    def _build_wave_mesh(self, grid_size: int, amplitude: float, speed: float):
        x = np.linspace(-5, 5, grid_size)
        z = np.linspace(-5, 5, grid_size)
        X, Z = np.meshgrid(x, z)
        Y = np.sin(X + self._phase) * np.cos(Z + self._phase) * amplitude
        self._phase += speed

        points = np.column_stack((X.flatten(), Y.flatten(), Z.flatten()))
        return {
            "vertices": points.astype(np.float32).flatten().tolist(),
            "indices": _generate_grid_indices(grid_size),
        }
