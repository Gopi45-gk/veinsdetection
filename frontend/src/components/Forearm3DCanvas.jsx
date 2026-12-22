import React, { useMemo, useRef } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { OrbitControls, Html } from '@react-three/drei';
import * as THREE from 'three';

const VEIN_CURVES = [
  {
    id: 'V1',
    name: 'Median Cubital (V1)',
    radius: 0.055,
    points: [
      [-1.7, 0.34, 0.16],
      [-0.85, 0.38, 0.08],
      [0.0, 0.41, 0.0],
      [0.85, 0.38, -0.1],
      [1.75, 0.34, -0.18],
    ],
  },
  {
    id: 'V2',
    name: 'Cephalic Branch (V2)',
    radius: 0.044,
    points: [
      [-1.8, 0.25, 0.36],
      [-0.9, 0.29, 0.32],
      [0.0, 0.35, 0.22],
      [0.9, 0.31, 0.28],
      [1.75, 0.26, 0.33],
    ],
  },
  {
    id: 'V3',
    name: 'Basilic Branch (V3)',
    radius: 0.036,
    points: [
      [-1.75, 0.24, -0.34],
      [-0.85, 0.28, -0.28],
      [0.05, 0.34, -0.22],
      [0.95, 0.28, -0.29],
      [1.75, 0.23, -0.35],
    ],
  },
];

function BloodCellParticles({ curve, count = 24, speed = 0.22, color = '#ff4d6d' }) {
  const meshRef = useRef();
  const dummy = useMemo(() => new THREE.Object3D(), []);
  const offsets = useMemo(() => Array.from({ length: count }, (_, i) => i / count), [count]);

  useFrame(({ clock }) => {
    if (!meshRef.current) return;
    const tBase = clock.getElapsedTime() * speed;
    for (let i = 0; i < count; i++) {
      const u = (tBase + offsets[i]) % 1;
      const pos = curve.getPointAt(u);
      dummy.position.copy(pos);
      dummy.scale.setScalar(0.022);
      dummy.updateMatrix();
      meshRef.current.setMatrixAt(i, dummy.matrix);
    }
    meshRef.current.instanceMatrix.needsUpdate = true;
  });

  return (
    <instancedMesh ref={meshRef} args={[null, null, count]}>
      <sphereGeometry args={[1, 8, 8]} />
      <meshStandardMaterial color={color} emissive={color} emissiveIntensity={1.6} />
    </instancedMesh>
  );
}

function ScanningBeam({ active = true }) {
  const beamRef = useRef();
  useFrame(({ clock }) => {
    if (!beamRef.current || !active) return;
    const x = Math.sin(clock.getElapsedTime() * 1.1) * 1.85;
    beamRef.current.position.x = x;
  });

  if (!active) return null;
  return (
    <group ref={beamRef}>
      <mesh rotation={[0, Math.PI / 2, 0]}>
        <ringGeometry args={[0.46, 0.54, 48]} />
        <meshBasicMaterial color="#00D4FF" transparent opacity={0.55} side={THREE.DoubleSide} />
      </mesh>
      <mesh position={[0, 0.48, 0]}>
        <planeGeometry args={[0.04, 0.95]} />
        <meshBasicMaterial color="#00D4FF" transparent opacity={0.25} side={THREE.DoubleSide} />
      </mesh>
    </group>
  );
}

function ForearmScene({ mode = 'surface', selectedVeinId = 'V1', showLabels = true, scanning = true }) {
  const curves = useMemo(
    () =>
      VEIN_CURVES.map((v) => ({
        ...v,
        curve: new THREE.CatmullRomCurve3(v.points.map((p) => new THREE.Vector3(...p))),
      })),
    []
  );

  const skinOpacity = mode === 'internal' ? 0.16 : mode === 'candidate' ? 0.34 : 0.46;
  const skinWireframe = mode === 'internal';

  return (
    <>
      <ambientLight intensity={0.65} />
      <pointLight position={[3, 4, 3]} intensity={1.8} color="#00D4FF" />
      <pointLight position={[-3, -2, -2]} intensity={1.0} color="#268FFF" />

      <group rotation={[0.18, -0.25, 0]}>
        {/* Tapered Human Forearm Mesh */}
        <mesh rotation={[0, 0, Math.PI / 2]}>
          <cylinderGeometry args={[0.42, 0.52, 4.0, 40, 12]} />
          <meshPhysicalMaterial
            color="#1b3554"
            transparent
            opacity={skinOpacity}
            wireframe={skinWireframe}
            roughness={0.45}
            metalness={0.08}
            transmission={mode === 'surface' ? 0.25 : 0}
          />
        </mesh>

        {/* Cross-sectional Lumen Ring in Internal Mode */}
        {mode === 'internal' && (
          <group position={[0, 0.41, 0]} rotation={[0, Math.PI / 2, 0]}>
            <mesh>
              <torusGeometry args={[0.085, 0.016, 16, 32]} />
              <meshStandardMaterial color="#00D4FF" emissive="#00D4FF" emissiveIntensity={0.8} />
            </mesh>
            <mesh>
              <torusGeometry args={[0.055, 0.01, 16, 32]} />
              <meshStandardMaterial color="#20C997" emissive="#20C997" emissiveIntensity={0.8} />
            </mesh>
          </group>
        )}

        {/* Superficial Veins + Particles */}
        {curves.map((v) => {
          const isSelected = selectedVeinId === v.id;
          const isTop = v.id === 'V1';
          const veinColor =
            mode === 'candidate'
              ? isSelected
                ? '#20C997'
                : isTop
                ? '#00D4FF'
                : '#268FFF'
              : isSelected
              ? '#00D4FF'
              : '#1f7ae0';

          return (
            <group key={v.id}>
              {/* Outer vessel wall */}
              <mesh>
                <tubeGeometry args={[v.curve, 48, v.radius, 14, false]} />
                <meshStandardMaterial
                  color={veinColor}
                  emissive={veinColor}
                  emissiveIntensity={isSelected ? 0.95 : 0.35}
                  transparent
                  opacity={mode === 'internal' ? 0.42 : 0.88}
                />
              </mesh>

              {/* Inner lumen in internal mode */}
              {mode === 'internal' && (
                <mesh>
                  <tubeGeometry args={[v.curve, 48, v.radius * 0.58, 12, false]} />
                  <meshStandardMaterial color="#0b2239" transparent opacity={0.85} />
                </mesh>
              )}

              {/* Animated Red Blood-Cell Particles (Illustrative) */}
              <BloodCellParticles
                curve={v.curve}
                count={mode === 'internal' ? 28 : 16}
                speed={0.18}
                color={isSelected ? '#ff5c7a' : '#e63956'}
              />

              {showLabels && (
                <Html position={v.points[2]} center distanceFactor={6}>
                  <div
                    className={`px-2 py-0.5 rounded text-[10px] font-mono whitespace-nowrap border pointer-events-none ${
                      isSelected
                        ? 'bg-[#20C997]/25 border-[#20C997] text-[#F3F7FC]'
                        : 'bg-[#07111F]/80 border-[#00D4FF]/40 text-[#00D4FF]'
                    }`}
                  >
                    {v.id}
                  </div>
                </Html>
              )}
            </group>
          );
        })}

        <ScanningBeam active={scanning} />
      </group>

      <OrbitControls enablePan={false} minDistance={2.4} maxDistance={6.2} />
    </>
  );
}

export default function Forearm3DCanvas({
  mode = 'surface',
  selectedVeinId = 'V1',
  showLabels = true,
  scanning = true,
  heightClass = 'h-[420px]',
}) {
  return (
    <div className={`relative w-full ${heightClass} rounded-xl overflow-hidden bg-[#07111F] border border-[#00D4FF]/20`}>
      <Canvas camera={{ position: [0, 1.35, 3.6], fov: 42 }}>
        <ForearmScene
          mode={mode}
          selectedVeinId={selectedVeinId}
          showLabels={showLabels}
          scanning={scanning}
        />
      </Canvas>
      <div className="absolute bottom-2.5 left-3 right-3 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
        <span className="px-2.5 py-1 rounded bg-[#07111F]/85 border border-[#00D4FF]/25 text-[10px] font-mono text-[#F3F7FC]/75">
          Conceptual 3D vascular anatomy — illustrative animation, not measured blood-flow or depth data.
        </span>
        <span className="px-2 py-1 rounded bg-[#0B1929]/85 border border-[#268FFF]/30 text-[10px] font-mono text-[#00D4FF]">
          Drag to rotate · Scroll to zoom
        </span>
      </div>
    </div>
  );
}
