import { useState, useEffect, useRef } from 'react';

export function useMeshStream(url) {
  const [meshData, setMeshData] = useState(null);
  const [stats, setStats] = useState({ cpu_percent: 0, ram_percent: 0, gpu_percent: 0 });
  const [isConnected, setIsConnected] = useState(false);
  const [fps, setFps] = useState(0);
  
  const wsRef = useRef(null);
  const frameCountRef = useRef(0);
  const lastTimeRef = useRef(performance.now());

  useEffect(() => {
    let reconnectTimer;
    const connect = () => {
      const ws = new WebSocket(url);
      
      ws.onopen = () => {
        setIsConnected(true);
        console.log('Connected to backend mesh stream');
      };

      ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          if (data.type === 'mesh_update') {
            setMeshData(data.mesh);
            setStats(data.stats);
            
            frameCountRef.current++;
            const now = performance.now();
            const elapsed = now - lastTimeRef.current;
            if (elapsed >= 1000) {
              setFps(Math.round((frameCountRef.current * 1000) / elapsed));
              frameCountRef.current = 0;
              lastTimeRef.current = now;
            }
          }
        } catch (err) {
          console.error('Error parsing message from backend:', err);
        }
      };

      ws.onclose = () => {
        setIsConnected(false);
        reconnectTimer = setTimeout(connect, 2000);
      };

      ws.onerror = (err) => ws.close();
      wsRef.current = ws;
    };

    connect();

    return () => {
      clearTimeout(reconnectTimer);
      if (wsRef.current) wsRef.current.close();
    };
  }, [url]);

  const triggerCapture = () => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ action: 'capture' }));
    }
  };

  return { meshData, stats, isConnected, fps, triggerCapture };
}
