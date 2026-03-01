# Real-Time GPU-Accelerated AI 3D Reconstruction Engine
# ======================================================
#
# QUICK START
# ──────────────────────────────────────────────────────
# 1.  Install dependencies
#       pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
#       pip install -r requirements.txt
#
# 2.  Run with default settings (left camera=0, right camera=1, CUDA)
#       python main.py
#
# 3.  Run on a single camera (left only, CPU fallback, small MiDaS model)
#       python main.py --left 0 --right 0 --device cpu --model MiDaS_small
#
# 4.  Run headless (no display window) saving meshes to ./meshes/
#       python main.py --no-display --output meshes
#
# 5.  Override mesh method
#       python main.py --mesh poisson
#
# KEY CONTROLS (display window)
#   q  → quit
#   s  → save point cloud snapshot
#
# ──────────────────────────────────────────────────────
# ARCHITECTURE OVERVIEW
# ──────────────────────────────────────────────────────
#
# ┌─────────────────────────────────────────────────────────────┐
# │                     3D Reconstruction Engine                │
# │                                                             │
# │  Thread 1: StereoCamera                                     │
# │    └─ cv2.VideoCapture (2× USB cams)                        │
# │    └─ Optional CUDA remap for stereo rectification          │
# │    └─ Drop-in latest frame into shared slot                 │
# │                           ↓                                 │
# │  Thread 2: MiDaS DepthEstimator (GPU)                       │
# │    └─ Resize + normalise on GPU tensor                      │
# │    └─ DPT transformer inference (FP16 CUDA)                 │
# │    └─ Bicubic upsample → full-res depth map                 │
# │                           ↓                                 │
# │  Thread 3: PointCloud + Mesh (CPU/GPU hybrid)               │
# │    └─ Vectorised back-projection (numpy meshgrid)           │
# │    └─ Open3D voxel downsample + normal estimation           │
# │    └─ TSDF marching cubes (Open3D CUDA) or Poisson (CPU)    │
# │    └─ Save .ply to disk                                     │
# │                           ↓                                 │
# │  Main Thread: Display + PerformanceMonitor                  │
# │    └─ 2×2 HUD panel (left, right, depth, stats)             │
# │    └─ Rolling FPS / latency / p95 per stage                 │
# │    └─ VRAM + CPU via pynvml / psutil                        │
# └─────────────────────────────────────────────────────────────┘
#
# GPU ACCELERATION POINTS
#   1. Stereo rectification   – cv2.cuda.remap (optional)
#   2. Depth inference        – DPT/MiDaS on CUDA, FP16 autocast
#   3. TSDF integration       – Open3D CUDA backend (≥0.17 with CUDA build)
#   4. Depth preprocessing    – PyTorch tensor on GPU
#
# BOTTLENECKS (ordered by impact)
#   1. MiDaS DPT_Large        – ~400 ms/frame on mid-range GPU → use DPT_Hybrid or MiDaS_small
#   2. Open3D normal estimation – ~80 ms CPU; use stride=2 to halve point count
#   3. Poisson reconstruction   – CPU only; prefer marching_cubes for real-time
#   4. USB 2.0 camera sync      – max ~15 FPS stereo; use USB 3.0 or hardware trigger
#   5. GPU→CPU tensor transfer  – minimise by keeping depth on GPU until needed
