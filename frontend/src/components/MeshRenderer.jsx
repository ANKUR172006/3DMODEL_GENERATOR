import React, { useMemo, useRef } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { OrbitControls, Grid, Environment } from '@react-three/drei';
import { EffectComposer, Bloom, Vignette, ChromaticAberration } from '@react-three/postprocessing';
import { BlendFunction } from 'postprocessing';
import * as THREE from 'three';

// A dynamic mesh component with a futuristic shader-like material
function DynamicMesh({ meshData, wireframe }) {
  const meshRef = useRef();

  // Subtle rotation animation to make it feel alive
  useFrame((state) => {
    if (meshRef.current) {
      meshRef.current.rotation.y = Math.sin(state.clock.elapsedTime * 0.2) * 0.1;
      meshRef.current.rotation.x = Math.sin(state.clock.elapsedTime * 0.1) * 0.05;
    }
  });

  const geometry = useMemo(() => {
    const geo = new THREE.BufferGeometry();
    
    if (meshData && meshData.vertices && meshData.indices) {
      const vertices = new Float32Array(meshData.vertices);
      const indices = new Uint32Array(meshData.indices);
      
      geo.setAttribute('position', new THREE.BufferAttribute(vertices, 3));
      geo.setIndex(new THREE.BufferAttribute(indices, 1));
      
      if (meshData.colors) {
        const colors = new Float32Array(meshData.colors);
        geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
      }
      
      geo.computeVertexNormals();
    }
    
    return geo;
  }, [meshData]);

  if (!meshData) {
    return (
      <mesh>
        <boxGeometry args={[1, 1, 1]} />
        <meshStandardMaterial color="#00ffcc" wireframe emissive="#00ffcc" emissiveIntensity={2} />
      </mesh>
    );
  }

  return (
    <mesh ref={meshRef} geometry={geometry}>
      <meshPhysicalMaterial 
        color={meshData?.colors && !wireframe ? "#ffffff" : (wireframe ? "#00ffcc" : "#0d1b2a")}
        emissive={wireframe ? "#00ffcc" : "#005f73"}
        emissiveIntensity={wireframe ? 0.8 : 0.2}
        wireframe={wireframe}
        vertexColors={!!meshData?.colors}
        side={THREE.DoubleSide}
        roughness={0.1}
        metalness={0.9}
        clearcoat={1.0}
        clearcoatRoughness={0.1}
        transparent={true}
        opacity={0.9}
      />
    </mesh>
  );
}

// Particle system to add depth and "research data" feel
function DataParticles() {
  const particlesRef = useRef();
  
  const particleParams = useMemo(() => {
    const count = 500;
    const pos = new Float32Array(count * 3);
    for (let i = 0; i < count * 3; i++) {
      pos[i] = (Math.random() - 0.5) * 20;
    }
    return { pos };
  }, []);

  useFrame((state) => {
    if (particlesRef.current) {
      particlesRef.current.rotation.y = state.clock.elapsedTime * 0.02;
    }
  });

  return (
    <points ref={particlesRef}>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" count={particleParams.pos.length / 3} array={particleParams.pos} itemSize={3} />
      </bufferGeometry>
      <pointsMaterial size={0.05} color="#00ffcc" transparent opacity={0.4} sizeAttenuation />
    </points>
  );
}

export default function MeshRenderer({ meshData, wireframe }) {
  return (
    <div style={{ width: '100%', height: '100%', position: 'absolute', top: 0, left: 0, zIndex: 1 }}>
      <Canvas camera={{ position: [0, 4, 12], fov: 50 }} dpr={[1, 2]}>
        {/* Make canvas background transparent to show HTML CSS background */}
        <color attach="background" args={['#050510']} />

        {/* Cinematic Lighting Setup */}
        <ambientLight intensity={0.2} />
        <directionalLight position={[10, 20, 10]} intensity={2.0} color="#00ffcc" />
        <spotLight position={[-10, 10, -10]} intensity={5} color="#ff0055" angle={0.5} penumbra={1} decay={2} />
        <pointLight position={[0, -5, 0]} intensity={2} color="#0077ff" />

        {/* High-end Physical Environment Map (simulated studio) */}
        <Environment preset="city" />

        {/* Simulated TSDF bounds grid */}
        <Grid 
          renderOrder={-1}
          position={[0, -5, 0]}
          infiniteGrid
          fadeDistance={30}
          fadeStrength={5}
          cellSize={1}
          sectionSize={5}
          cellColor="#003333"
          sectionColor="#00ffcc"
        />

        {/* The reconstructed mesh */}
        <group position={[0, -2, 0]}>
          <DynamicMesh meshData={meshData} wireframe={wireframe} />
          <DataParticles />
        </group>

        <OrbitControls 
          enableDamping 
          dampingFactor={0.05} 
          minDistance={2} 
          maxDistance={40}
          maxPolarAngle={Math.PI / 2 + 0.1} // Prevent going completely under the grid
        />

        {/* Unreal-Engine Style Post Processing */}
        <EffectComposer disableNormalPass>
          <Bloom 
            luminanceThreshold={0.2}
            mipmapBlur
            intensity={1.5}
            radius={0.8}
          />
          <ChromaticAberration 
            blendFunction={BlendFunction.NORMAL}
            offset={[0.002, 0.002]} // subtle chromatic aberration mimicking lens distortion
          />
          <Vignette eskil={false} offset={0.1} darkness={1.1} />
        </EffectComposer>
      </Canvas>
    </div>
  );
}
