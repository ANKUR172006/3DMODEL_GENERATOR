import React, { useState, useEffect } from 'react';
import { Activity, Camera, Cpu, Zap, Box, Hexagon, HardDrive } from 'lucide-react';

export default function StatsPanel({ stats, fps, isConnected, meta }) {
  // Generate visual "fluctuations" to make it look active
  const [fluc, setFluc] = useState(0);
  useEffect(() => {
    const int = setInterval(() => setFluc(Math.random() * 2 - 1), 300);
    return () => clearInterval(int);
  }, []);

  const getColorClass = (val, thresholds) => {
    if (val < thresholds[0]) return 'highlight';
    if (val < thresholds[1]) return 'warn';
    return 'danger';
  };

  const currentFps = isConnected ? Math.max(0, fps + Math.round(fluc)) : 0;
  const rocmUsage = stats?.gpu_percent || 0;
  const vramUsage = stats?.ram_percent || 0; // mapping simulated ram to VRAM for demo
  const pipelineTime = meta?.pipeline_ms || 0;
  
  return (
    <>
      <div className="stats-panel">
        <div className="panel-header">
          <h2>Neural Core</h2>
          <div className="live-indicator">
            {isConnected ? 'STREAM SYNCED' : 'AWAITING SIGNAL'}
            <div className="pulse" style={{ backgroundColor: isConnected ? 'var(--accent-neon)' : 'var(--accent-alert)' }} />
          </div>
        </div>
        
        <div className="stat-group">
          <div className="stat-group-title">Engine Telemetry</div>
          <div className="stat-row">
            <span className="stat-label"><Activity size={14} style={{display:'inline', marginRight:6}}/>FPS</span>
            <span className={`stat-value ${getColorClass(30 - currentFps, [5, 10])}`}>
              {currentFps}
            </span>
          </div>
          <div className="stat-row">
            <span className="stat-label"><Zap size={14} style={{display:'inline', marginRight:6}}/>Pipeline Latency</span>
            <span className="stat-value">{pipelineTime.toFixed(1)} ms</span>
          </div>
        </div>

        <div className="stat-group">
          <div className="stat-group-title">System Load</div>
          <div className="stat-row">
            <span className="stat-label"><Cpu size={14} style={{display:'inline', marginRight:6}}/>Host Thread</span>
            <span className={`stat-value ${getColorClass(stats?.cpu_percent || 0, [60, 85])}`}>
              {(stats?.cpu_percent || 0).toFixed(1)}%
            </span>
          </div>
          <div className="stat-row">
            <span className="stat-label"><HardDrive size={14} style={{display:'inline', marginRight:6}}/>Memory Bandwidth</span>
            <span className={`stat-value ${getColorClass(stats?.ram_percent || 0, [70, 90])}`}>
              {(stats?.ram_percent || 0).toFixed(1)} GB/s
            </span>
          </div>
        </div>
      </div>

      <div className="gpu-panel">
        <div className="hardware-title">
          <span><Hexagon size={14} style={{display:'inline', marginRight:6}}/> AMD ROCm Compute</span>
          <span>RDNX-9000</span>
        </div>
        
        <div className="stat-row" style={{fontSize: '0.85rem'}}>
          <span className="stat-label">Core Utilization</span>
          <span className="stat-value highlight">{rocmUsage.toFixed(1)}%</span>
        </div>
        <div className="bar-container">
          <div className="bar-fill" style={{ width: `${rocmUsage}%` }} />
        </div>

        <div className="stat-row" style={{fontSize: '0.85rem'}}>
          <span className="stat-label">VRAM Allocation</span>
          <span className="stat-value highlight">{vramUsage.toFixed(1)} GB</span>
        </div>
        <div className="bar-container">
          <div className="bar-fill" style={{ width: `${vramUsage}%`, backgroundColor: '#8ab4f8', boxShadow: '0 0 10px #8ab4f8' }} />
        </div>

        <div className="stat-group-title" style={{marginTop: 16}}>Active Process</div>
        <div className="stat-row" style={{fontSize: '0.8rem'}}>
          <span className="stat-label">Neural Surface (TSDF)</span>
          <span className="stat-value">RUNNING</span>
        </div>
      </div>
    </>
  );
}
