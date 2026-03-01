import asyncio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from pipeline import InferencePipeline
from monitor_fastapi import get_system_stats

app = FastAPI(title="3D Reconstruction Engine")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# The pipeline instance
pipeline = InferencePipeline()

class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                pass

manager = ConnectionManager()

@app.on_event("startup")
async def startup_event():
    # Start the background pipeline when the server starts
    pipeline.start()
    asyncio.create_task(broadcast_loop())

@app.on_event("shutdown")
async def shutdown_event():
    pipeline.stop()

async def broadcast_loop():
    """Continuously fetch the latest mesh from the pipeline and broadcast it to connected clients."""
    while pipeline.is_running:
        mesh_data = await pipeline.get_latest_mesh()
        meta = await pipeline.get_latest_meta()
        if mesh_data:
            stats = get_system_stats()
            # We bundle the mesh data and the stats together
            message = {
                "type": "mesh_update",
                "mesh": mesh_data,
                "stats": meta if meta.get("cpu_percent") else stats, 
                "meta": meta
            }
            await manager.broadcast(message)
        
        # Target ~20-25 FPS broadcast rate if data is available
        await asyncio.sleep(1 / 25.0)

@app.post("/upload-images")
async def upload_images(
    front: UploadFile = File(...),
    side: UploadFile = File(...),
    back: UploadFile = File(...)
):
    front_data = await front.read()
    side_data = await side.read()
    back_data = await back.read()
    
    # Pass data to pipeline to process into a 3D mesh
    pipeline.process_images(front_data, side_data, back_data)
    
    return {"status": "success", "message": "Images received."}

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            import json
            try:
                payload = json.loads(data)
                if payload.get("action") == "capture":
                    pipeline.trigger_capture()
            except Exception:
                pass
    except WebSocketDisconnect:
        manager.disconnect(websocket)

if __name__ == "__main__":
    uvicorn.run("main_fastapi:app", host="0.0.0.0", port=8000, reload=True)
