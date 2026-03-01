"""Depth-to-point-cloud conversion with optional Open3D support."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import open3d as o3d  # type: ignore
except Exception:  # pragma: no cover - environment-dependent import
    o3d = None

log = logging.getLogger(__name__)


@dataclass
class NumpyPointCloud:
    """Lightweight point-cloud container used when Open3D is unavailable."""

    points: np.ndarray
    colors: Optional[np.ndarray] = None
    normals: Optional[np.ndarray] = None

    def has_colors(self) -> bool:
        return self.colors is not None and len(self.colors) == len(self.points)

    def has_normals(self) -> bool:
        return self.normals is not None and len(self.normals) == len(self.points)


class PointCloudBuilder:
    """Back-projects a depth map into a point cloud."""

    def __init__(
        self,
        fx: float = 525.0,
        fy: float = 525.0,
        cx: float = 319.5,
        cy: float = 239.5,
        depth_scale: float = 1000.0,
        max_depth: float = 5.0,
        stride: int = 2,
        voxel_down: float = 0.02,
        estimate_normals: bool = True,
    ) -> None:
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.depth_scale = depth_scale
        self.max_depth = max_depth
        self.stride = max(1, int(stride))
        self.voxel_down = voxel_down
        self.estimate_normals = estimate_normals

        self._cached_shape: Optional[tuple[int, int]] = None
        self._u_grid: Optional[np.ndarray] = None
        self._v_grid: Optional[np.ndarray] = None

    def build(self, depth_map: np.ndarray, color_image: Optional[np.ndarray] = None):
        """Build and return either an Open3D point cloud or a NumpyPointCloud."""
        t0 = time.perf_counter()

        h, w = depth_map.shape
        depth_s = depth_map[:: self.stride, :: self.stride]
        color_s = color_image[:: self.stride, :: self.stride] if color_image is not None else None

        hs, ws = depth_s.shape
        self._rebuild_grids_if_needed((hs, ws))

        eps = 1e-6
        disp = depth_s.clip(eps, 1.0)
        depth_m = (1.0 / disp) * (self.max_depth / (1.0 / eps))
        depth_m = depth_m.clip(0.0, self.max_depth)
        valid = depth_m > 0.01

        x = (self._u_grid - self.cx / self.stride) * depth_m / self.fx
        y = (self._v_grid - self.cy / self.stride) * depth_m / self.fy
        z = depth_m
        pts = np.stack([x[valid], y[valid], z[valid]], axis=-1).astype(np.float32)

        colors = None
        if color_s is not None:
            rgb = color_s[:, :, ::-1].astype(np.float32) / 255.0
            colors = rgb[valid].astype(np.float32)

        if o3d is None:
            pcd = NumpyPointCloud(points=pts, colors=colors)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            log.debug("Numpy point cloud built: %d pts in %.1f ms", len(pts), elapsed_ms)
            return pcd

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        if colors is not None:
            pcd.colors = o3d.utility.Vector3dVector(colors)

        if self.voxel_down > 0:
            pcd = pcd.voxel_down_sample(self.voxel_down)

        if self.estimate_normals and len(pcd.points) > 10:
            radius = self.voxel_down * 2 if self.voxel_down > 0 else 0.04
            pcd.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30)
            )
            pcd.orient_normals_towards_camera_location(np.array([0.0, 0.0, 0.0]))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        log.debug("Open3D point cloud built: %d pts in %.1f ms", len(pcd.points), elapsed_ms)
        return pcd

    def save_snapshot(
        self,
        depth_map: np.ndarray,
        color_image: Optional[np.ndarray],
        output_dir: str,
        tag: str = "snapshot",
    ) -> Path:
        """Build a point cloud and save it as PLY."""
        cloud = self.build(depth_map, color_image)
        path = Path(output_dir) / f"{tag}_{int(time.time())}.ply"

        if o3d is not None and hasattr(cloud, "points"):
            o3d.io.write_point_cloud(str(path), cloud)
        else:
            self._write_ply_points(path, cloud.points, cloud.colors)

        log.info("Point cloud snapshot -> %s", path)
        return path

    def _rebuild_grids_if_needed(self, shape: tuple[int, int]) -> None:
        if shape == self._cached_shape:
            return
        h, w = shape
        cols = np.arange(w, dtype=np.float32)
        rows = np.arange(h, dtype=np.float32)
        self._u_grid, self._v_grid = np.meshgrid(cols, rows)
        self._cached_shape = shape

    @staticmethod
    def _write_ply_points(path: Path, points: np.ndarray, colors: Optional[np.ndarray]) -> None:
        has_color = colors is not None and len(colors) == len(points)
        with path.open("w", encoding="utf-8") as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(points)}\n")
            f.write("property float x\nproperty float y\nproperty float z\n")
            if has_color:
                f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
            f.write("end_header\n")
            if has_color:
                rgb = np.clip(colors * 255.0, 0, 255).astype(np.uint8)
                for p, c in zip(points, rgb):
                    f.write(f"{p[0]} {p[1]} {p[2]} {int(c[0])} {int(c[1])} {int(c[2])}\n")
            else:
                for p in points:
                    f.write(f"{p[0]} {p[1]} {p[2]}\n")
