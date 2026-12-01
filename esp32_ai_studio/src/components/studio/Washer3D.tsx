import { Canvas, useFrame } from "@react-three/fiber";
import { ContactShadows, Environment, OrbitControls, RoundedBox, Text } from "@react-three/drei";
import { forwardRef, useImperativeHandle, useRef } from "react";
import type { OrbitControls as OrbitImpl } from "three-stdlib";
import * as THREE from "three";
import { PROGRAMS, type WasherSettings } from "@/lib/washer/schema";

// Physical material palette for the appliance (scene materials, not UI colors).
const MAT = {
  body: "#f2f1ee",
  panel: "#e6e4df",
  chrome: "#c9cbcd",
  glass: "#1d2a33",
  drum: "#9aa1a6",
  display: "#0e1418",
  lcd: "#9fe0d2",
  ledOn: "#5fd3b8",
  ledOff: "#3a4247",
  knob: "#d8d7d3",
};

function Drum({ rpm, running }: { rpm: number; running: boolean }) {
  const ref = useRef<THREE.Group>(null);
  const speed = useRef(0);
  useFrame((_, dt) => {
    const target = running ? Math.max(1.2, (rpm / 1400) * 14) : 0;
    speed.current += (target - speed.current) * Math.min(1, dt * 1.5);
    if (ref.current) ref.current.rotation.z -= speed.current * dt;
  });
  return (
    <group ref={ref} position={[0, -0.12, 0.42]}>
      <mesh rotation={[Math.PI / 2, 0, 0]}>
        <cylinderGeometry args={[0.36, 0.36, 0.3, 48, 1, true]} />
        <meshStandardMaterial color={MAT.drum} metalness={0.9} roughness={0.35} side={THREE.DoubleSide} />
      </mesh>
      {[0, 1, 2].map((i) => (
        <mesh key={i} rotation={[0, 0, (i * Math.PI * 2) / 3]} position={[0, 0, 0]}>
          <boxGeometry args={[0.05, 0.62, 0.22]} />
          <meshStandardMaterial color={MAT.chrome} metalness={0.8} roughness={0.3} />
        </mesh>
      ))}
      <mesh position={[0, 0, -0.15]}>
        <circleGeometry args={[0.36, 48]} />
        <meshStandardMaterial color={MAT.drum} metalness={0.85} roughness={0.45} />
      </mesh>
    </group>
  );
}

function Led({ on, x, label }: { on: boolean; x: number; label: string }) {
  return (
    <group position={[x, 0.66, 0.58]}>
      <mesh>
        <circleGeometry args={[0.014, 20]} />
        <meshStandardMaterial color={on ? MAT.ledOn : MAT.ledOff} emissive={on ? MAT.ledOn : "#000"} emissiveIntensity={on ? 2 : 0} />
      </mesh>
      <Text position={[0, -0.04, 0]} fontSize={0.022} color="#6b6f72" anchorX="center">{label}</Text>
    </group>
  );
}

function Machine({ settings, running }: { settings: WasherSettings | null; running: boolean }) {
  const s = settings;
  const progIndex = s ? PROGRAMS.indexOf(s.program) : 0;
  const knob = useRef<THREE.Group>(null);
  useFrame((_, dt) => {
    const target = -((progIndex / (PROGRAMS.length - 1)) * Math.PI * 1.5 - Math.PI * 0.75);
    if (knob.current) knob.current.rotation.z += (target - knob.current.rotation.z) * Math.min(1, dt * 6);
  });
  return (
    <group position={[0, -0.05, 0]}>
      <RoundedBox args={[1.2, 1.5, 1.1]} radius={0.06} smoothness={6}>
        <meshPhysicalMaterial color={MAT.body} roughness={0.35} clearcoat={0.6} clearcoatRoughness={0.25} />
      </RoundedBox>
      {/* control panel */}
      <RoundedBox args={[1.16, 0.26, 0.04]} radius={0.015} position={[0, 0.6, 0.54]}>
        <meshStandardMaterial color={MAT.panel} roughness={0.5} />
      </RoundedBox>
      {/* program dial */}
      <group position={[-0.36, 0.6, 0.57]}>
        <mesh rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[0.085, 0.09, 0.04, 48]} />
          <meshStandardMaterial color={MAT.knob} metalness={0.6} roughness={0.25} />
        </mesh>
        <group ref={knob} position={[0, 0, 0.021]}>
          <mesh position={[0, 0.055, 0]}>
            <boxGeometry args={[0.012, 0.04, 0.004]} />
            <meshStandardMaterial color={MAT.display} />
          </mesh>
        </group>
        <Text position={[0, -0.11, 0]} fontSize={0.026} color="#55595c" anchorX="center">
          {(s?.program ?? "off").toUpperCase()}
        </Text>
      </group>
      {/* display */}
      <RoundedBox args={[0.34, 0.12, 0.01]} radius={0.01} position={[0.08, 0.61, 0.565]}>
        <meshStandardMaterial color={MAT.display} roughness={0.2} />
      </RoundedBox>
      <Text position={[0.08, 0.615, 0.572]} fontSize={0.05} color={MAT.lcd} anchorX="center" anchorY="middle" letterSpacing={0.04}>
        {s ? `${s.temperature === 0 ? "COLD" : `${s.temperature}°`}  ${s.spin}` : "— —"}
      </Text>
      <Text position={[0.08, 0.565, 0.572]} fontSize={0.018} color="#6f8a85" anchorX="center">
        {s ? s.intensity.toUpperCase() : "AWAITING PROGRAM"}
      </Text>
      <Led on={!!s?.prewash} x={0.34} label="PRE" />
      <Led on={!!s?.extraRinse} x={0.42} label="RINSE+" />
      <Led on={running} x={0.5} label="RUN" />
      {/* door */}
      <group position={[0, -0.12, 0.55]}>
        <mesh>
          <torusGeometry args={[0.4, 0.045, 32, 96]} />
          <meshStandardMaterial color={MAT.chrome} metalness={1} roughness={0.18} />
        </mesh>
        <mesh position={[0, 0, 0.005]}>
          <circleGeometry args={[0.37, 64]} />
          <meshPhysicalMaterial color={MAT.glass} transmission={0.85} roughness={0.05} thickness={0.2} transparent opacity={0.45} />
        </mesh>
      </group>
      <Drum rpm={s?.spin ?? 0} running={running} />
      {/* kick plate */}
      <mesh position={[0, -0.7, 0.552]}>
        <boxGeometry args={[1.1, 0.06, 0.005]} />
        <meshStandardMaterial color={MAT.panel} />
      </mesh>
    </group>
  );
}

export interface Washer3DHandle { resetCamera: () => void }

const Washer3D = forwardRef<Washer3DHandle, { settings: WasherSettings | null; running: boolean }>(
  function Washer3D({ settings, running }, ref) {
    const controls = useRef<OrbitImpl>(null);
    useImperativeHandle(ref, () => ({ resetCamera: () => controls.current?.reset() }));
    return (
      <Canvas frameloop={running ? "always" : "demand"} camera={{ position: [2.1, 0.9, 3.9], fov: 32 }} dpr={[1, 2]} shadows>
        <ambientLight intensity={0.5} />
        <directionalLight position={[3, 4, 3]} intensity={1.4} castShadow />
        <Environment preset="apartment" />
        <Machine settings={settings} running={running} />
        <ContactShadows position={[0, -0.81, 0]} opacity={0.35} scale={4} blur={2.4} far={1.5} />
        <OrbitControls ref={controls} enablePan={false} minDistance={1.8} maxDistance={5} minPolarAngle={0.3} maxPolarAngle={Math.PI / 2 - 0.02} target={[0, 0, 0]} />
      </Canvas>
    );
  },
);
export default Washer3D;
