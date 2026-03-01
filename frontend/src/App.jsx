import React, { useState } from 'react';
import MeshRenderer from './components/MeshRenderer';
import StatsPanel from './components/StatsPanel';
import { useMeshStream } from './hooks/useMeshStream';
import { UploadCloud, RefreshCw, Cpu, CheckCircle } from 'lucide-react';

const WS_URL = 'ws://localhost:8000/ws';
const API_URL = 'http://localhost:8000';

// Flow States: 0=UPLOAD, 1=READY, 2=PROCESSING, 3=VIEWING
export default function App() {
  const { meshData, stats, isConnected, fps, triggerCapture } = useMeshStream(WS_URL);
  const [wireframe, setWireframe] = useState(false);
  
  const [appState, setAppState] = useState(0);
  const [images, setImages] = useState({ front: null, side: null, back: null });

  const handleFileChange = (e, position) => {
    const file = e.target.files[0];
    if (file) {
      setImages(prev => {
        const next = { ...prev, [position]: file };
        // If all 3 are uploaded, auto-transition to READY
        if (next.front && next.side && next.back && appState === 0) {
          setAppState(1);
        }
        return next;
      });
    }
  };

  const handleCapture = async () => {
    setAppState(2); // Move to Processing
    
    const formData = new FormData();
    formData.append('front', images.front);
    formData.append('side', images.side);
    formData.append('back', images.back);

    try {
      // Fake the capture flash and processing delay visually while uploading
      await fetch(`${API_URL}/upload-images`, {
        method: 'POST',
        body: formData,
      });

      // The backend will broadcast the mesh over WS when ready.
      // We will move to state 3 after a small delay to simulate processing.
      setTimeout(() => {
        setAppState(3); // View model
      }, 2500);
      
    } catch (error) {
      console.error('Upload failed', error);
      setAppState(1); // Revert if failed
    }
  };

  const resetFlow = () => {
    setImages({ front: null, side: null, back: null });
    setAppState(0);
  };

  return (
    <>
      <StatsPanel stats={stats} fps={fps} isConnected={isConnected} meta={stats} />
      
      {/* State 0: Image Upload Overlay */}
      {appState === 0 && (
        <div className="overlay-center">
          <div className="glass-card">
            <h2 className="title-glitch"><UploadCloud className="spin-slow" /> UPLOAD TENSOR IMAGES</h2>
            <p className="subtext" style={{ textAlign: "center", marginBottom: "1.5rem" }}>
              Provide 3 angles for neural 3D reconstruction
            </p>
            <div className="cam-list">
              {['front', 'side', 'back'].map((pos) => (
                <div key={pos} className={`cam-item ${images[pos] ? 'online' : ''}`}>
                  <span>{pos.toUpperCase()} CAMERA (0x0{pos === 'front' ? '1' : pos === 'side' ? '2' : '3'})</span>
                  <input 
                    type="file" 
                    accept="image/*" 
                    onChange={(e) => handleFileChange(e, pos)} 
                    style={{ display: 'none' }}
                    id={`upload-${pos}`}
                  />
                  <label htmlFor={`upload-${pos}`} className="cyber-button-small" style={{ cursor: 'pointer' }}>
                    {images[pos] ? 'LOADED' : 'UPLOAD'}
                  </label>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* State 1: Ready to Process */}
      {appState === 1 && (
        <div className="overlay-center">
          <div className="glass-card ready-card">
            <h2><CheckCircle color="#00ffcc" /> TENSORS SYNCHRONIZED</h2>
            <p className="subtext">All 3 angles loaded. Ready for depth estimation and fusion.</p>
            <div className="cam-list" style={{opacity: 0.5, marginBottom: '1rem', marginTop: '1rem'}}>
               <div className="cam-item online"><span>FRONT</span><span>OK</span></div>
               <div className="cam-item online"><span>SIDE</span><span>OK</span></div>
               <div className="cam-item online"><span>BACK</span><span>OK</span></div>
            </div>
            <button className="cyber-button pulse" onClick={handleCapture}>
              <Cpu size={24} /> GENERATE 3D MODEL
            </button>
          </div>
        </div>
      )}

      {/* State 2: Processing */}
      {appState === 2 && (
        <div className="overlay-center">
          <div className="glass-card">
             <h2><Cpu className="spin" /> NEURAL FUSION ACTIVE</h2>
             <div className="progress-bar-container">
               <div className="progress-bar-fill slide-fill" />
             </div>
             <p className="subtext" style={{marginTop: '1rem'}}>Executing MiDaS Depth Estimation...</p>
             <p className="subtext">Running Open3D TSDF Integration on ROCm...</p>
          </div>
          {/* Flash Effect on capture */}
          <div className="screen-flash" />
        </div>
      )}

      {/* State 3: Viewing Model */}
      {appState === 3 && (
        <>
          <div className="controls-panel">
            <label>
              <input 
                type="checkbox" 
                checked={wireframe} 
                onChange={(e) => setWireframe(e.target.checked)} 
              />
              Hologram Wireframe Match
            </label>
            <button className="cyber-button-small" onClick={resetFlow}>
              <RefreshCw size={14} /> NEW SCAN
            </button>
          </div>
          
          <MeshRenderer meshData={meshData} wireframe={wireframe} />
        </>
      )}
    </>
  );
}
