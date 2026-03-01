# Real-Time GPU-Accelerated AI 3D Reconstruction Engine

A full-stack application for capturing, reasoning, and streaming 3D mesh data in real-time.

## Architecture
- **Backend**: FastAPI, WebSockets, simulated PyTorch/Open3D inference pipeline, and psutil monitoring.
- **Frontend**: Vite + React, `@react-three/fiber` for 3D rendering, custom WebSocket hooks for real-time mesh updates.

## Prerequisites
- Node.js (v18+)
- Python (3.10+)

## Setup Instructions

### 1. Backend Setup
1. Open a terminal and navigate to the backend directory:
   ```bash
   cd backend
   ```
2. (Optional but recommended) Create and activate a python virtual environment:
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On Mac/Linux:
   source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *Note: In the simulated pipeline provided, libraries like `opencv-python`, `torch`, and `open3d` are installed as placeholders for a real vision-depth pipeline.*

4. Run the backend server:
   ```bash
   python main.py
   ```
   The backend will start a WebSocket stream at `ws://localhost:8000/ws`.

### 2. Frontend Setup
1. Open a new terminal and navigate to the frontend directory:
   ```bash
   cd frontend
   ```
2. Install dependencies:
   ```bash
   npm install
   ```
3. Run the development server:
   ```bash
   npm run dev
   ```
4. Open your browser and navigate to the local URL (usually `http://localhost:5173/`).

## Usage
Once both servers are running:
- The UI will show **LIVE** connection status.
- A simulated wavy grid mesh will be streamed at ~30 FPS from the backend.
- You can toggle wireframe mode and rotate/zoom the 3D canvas.
- System stats (CPU, RAM, GPU proxy) are updated in real-time.
