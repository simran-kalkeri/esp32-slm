import { Fragment, lazy, Suspense, useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { ArrowUp, ChevronRight, Clock, Cpu, Laptop, Plus, RotateCcw, Square, Usb, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { formatBytes, inspectModel, type RegisteredModel } from "@/lib/washer/models";
import { Esp32Link, type BoardInfo } from "@/lib/washer/esp32";
import {
  parseModelOutput,
  SYSTEM_PROMPT,
  type ParseResult,
  type ValidationResult,
  type WasherSettings,
} from "@/lib/washer/schema";
import type { Washer3DHandle } from "./Washer3D";

// ── Lightweight drag-resize handle ──────────────────────────────────────────
// containerRef must be attached to the flex container that holds all panels
// (i.e. <main ref={containerRef}>).  Both handles share the same ref.
function useDragResize(
  containerRef: React.RefObject<HTMLDivElement | null>,
  storageKey: string,
  defaultPct: number,
  minPct: number,
  maxPct: number,
) {
  const [pct, setPct] = useState<number>(() => {
    try { const v = sessionStorage.getItem(storageKey); return v ? Number(v) : defaultPct; } catch { return defaultPct; }
  });
  const dragging = useRef(false);

  const onMouseDown = useCallback((e: React.MouseEvent) => {
    e.preventDefault();
    dragging.current = true;
    const container = containerRef.current;
    if (!container) return;

    const onMove = (mv: MouseEvent) => {
      if (!dragging.current) return;
      const rect = container.getBoundingClientRect();
      const newPct = Math.min(maxPct, Math.max(minPct, ((mv.clientX - rect.left) / rect.width) * 100));
      setPct(newPct);
      try { sessionStorage.setItem(storageKey, String(newPct)); } catch { /* */ }
    };
    const onUp = () => { dragging.current = false; window.removeEventListener("mousemove", onMove); window.removeEventListener("mouseup", onUp); };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  }, [containerRef, storageKey, minPct, maxPct]);

  const DragHandle = (
    <div
      onMouseDown={onMouseDown}
      className="group relative z-10 flex w-3 shrink-0 cursor-col-resize select-none items-center justify-center"
      role="separator"
      aria-orientation="vertical"
    >
      <div className="h-10 w-0.5 rounded-full bg-border transition-colors group-hover:bg-primary group-active:bg-primary" />
    </div>
  );

  return { pct, DragHandle };
}

const Washer3D = lazy(() => import("./Washer3D"));

type Target = "pc" | "esp32";

interface RunResult {
  target: Target;
  modelName: string;
  prompt: string;
  raw: string;
  error?: string;
  timings?: Record<string, string>;
  parse?: ParseResult;
  validation?: ValidationResult | undefined;
  gateDecision?: {
    status: string;
    action: string;
    can_actuate_motor: boolean;
    can_heat_water: boolean;
    reasons: string[];
    unresolved_constraints: string[];
  };
  frame?: Record<string, unknown>;
  compactWokwi?: Record<string, unknown>;
  rawPredictions?: Record<string, unknown>;
  adjustedPredictions?: Record<string, unknown>;
  resolvedPredictions?: Record<string, unknown>;
  acceptedCommand?: Record<string, unknown>;
  rawLogits?: Record<string, number[]>;
  tokenization?: { input_ids: number[]; attention_mask: number[]; wordpiece_tokens: string[] };
  perHeadConfidences?: Record<string, number>;
  ruleTrace?: Record<string, unknown>;
  candidateTrace?: Record<string, unknown>;
}

const EXAMPLES = [
  "Wash my cotton clothes at 40°C, use a gentle cycle, and do not enable pre-wash.",
  "Quick wash for gym clothes, cold water, 800 rpm.",
  "Heavily soiled towels at 60 degrees with pre-wash and an extra rinse.",
  "Delicate silk blouse, 30°C, no spin.",
];

const FIELD_LABEL: Record<keyof WasherSettings, string> = {
  program: "Program",
  temperature: "Temperature",
  spin: "Spin",
  intensity: "Intensity",
  prewash: "Pre-wash",
  extraRinse: "Extra rinse",
};

function fmt(k: keyof WasherSettings, v: WasherSettings[keyof WasherSettings]) {
  if (k === "temperature") return v === 0 ? "Cold" : `${v}°C`;
  if (k === "spin") return v === 0 ? "No spin" : `${v} rpm`;
  if (typeof v === "boolean") return v ? "On" : "Off";
  return String(v).charAt(0).toUpperCase() + String(v).slice(1);
}

export default function Studio() {
  const [models, setModels] = useState<RegisteredModel[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [target, setTarget] = useState<Target>("pc");
  const [prompt, setPrompt] = useState("");
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");
  const [stream, setStream] = useState("");
  const [result, setResult] = useState<RunResult | null>(null);
  const [settings, setSettings] = useState<WasherSettings | null>(null);
  const [drumRunning, setDrumRunning] = useState(false);
  const [board, setBoard] = useState<BoardInfo | null>(null);
  const [boardError, setBoardError] = useState("");
  const [serialLog, setSerialLog] = useState<string[]>([]);
  const [inspecting, setInspecting] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);
  const linkRef = useRef<Esp32Link | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const washerRef = useRef<Washer3DHandle>(null);
  const [serialOk, setSerialOk] = useState(false);

  // ── Resizable panels ──────────────────────────────────────────────────────
  // mainRef is shared between both handles so they can measure the container.
  // Handle 1 controls the left panel width (as % of main).
  // Handle 2 controls left + middle combined width; right takes the rest.
  const mainRef = useRef<HTMLDivElement>(null);
  const { pct: leftPct, DragHandle: DragHandle1 } = useDragResize(mainRef, "studio-left-pct", 22, 14, 40);
  const { pct: midRightBoundaryPct, DragHandle: DragHandle2 } = useDragResize(mainRef, "studio-mid-pct", 62, 40, 82);
  // middle section width = midRightBoundaryPct - leftPct (clamped so middle ≥ 20%)
  const middlePct = Math.max(20, midRightBoundaryPct - leftPct);

  useEffect(() => setSerialOk(Esp32Link.supported()), []);
  useEffect(() => {
    if (!drumRunning) return;
    const t = setTimeout(() => setDrumRunning(false), 9000);
    return () => clearTimeout(t);
  }, [drumRunning, settings]);

  const selected = models.find((m) => m.id === selectedId) ?? null;

  async function onFiles(files: FileList | null) {
    if (!files?.length) return;
    setInspecting(true);
    const added: RegisteredModel[] = [];
    for (const f of Array.from(files)) added.push(await inspectModel(f));
    setModels((m) => [...m, ...added]);
    setSelectedId((id) => id ?? added[0]?.id ?? null);
    setInspecting(false);
  }

  async function connectBoard() {
    setBoardError("");
    const link = new Esp32Link();
    link.onLog = (l) => setSerialLog((s) => [...s.slice(-199), l]);
    link.onDisconnect = () => { setBoard(null); linkRef.current = null; setBoardError("Board disconnected."); };
    try {
      await link.connect();
      linkRef.current = link;
      try { setBoard(await link.info()); }
      catch (e) { setBoard({}); setBoardError(`Connected, but no info reply: ${(e as Error).message}`); }
    } catch (e) {
      setBoardError((e as Error).message);
    }
  }

  const canRun =
    !busy && prompt.trim().length > 0 &&
    // Serial is currently diagnostics only. The connected demo firmware does not
    // implement the frozen 3D.6 structured-command contract.
    target === "pc" && !!selected?.pcSupported;

  async function run() {
    const p = prompt.trim();
    if (!p) return;
    setBusy(true); setStream(""); setResult(null);
    const base: RunResult = { target, modelName: target === "pc" ? selected!.name : board?.model ?? "On-device model", prompt: p, raw: "" };
    try {
      let raw = "";
      let timings: Record<string, string> = {};
      if (target === "pc") {
        abortRef.current = new AbortController();
        if (selected!.format === "onnx" && selected!.onnxOk) {
          // ── ONNX path: our washer-BERT 31-head classifier & post-neural pipeline ──
          const { runOnnx } = await import("@/lib/washer/onnx-runtime");
          const r = await runOnnx(selected!.id, selected!.file, p, {
            onProgress: setStatus,
          });
          raw = JSON.stringify(r.rawPredictions, null, 2);
          timings = {
            "ONNX inference": `${r.latencyMs.toFixed(1)} ms`,
            "Runtime": "ONNX Runtime Web · WASM · this browser",
            "Architecture": "BERT-mini · 31 classification heads",
            "Gate Status": r.gateDecision.status,
            "Gate Action": r.gateDecision.action,
            "Gate motor decision (PC reference only)": r.gateDecision.can_actuate_motor ? "permit candidate" : "denied",
            "Gate heater decision (PC reference only)": r.gateDecision.can_heat_water ? "permit candidate" : "denied",
            "Resolved Program": String(r.resolvedPredictions["program_concept"] ?? "—"),
            "Resolved Temp": String(r.resolvedPredictions["temperature"] ?? "—"),
            "Resolved Spin": String(r.resolvedPredictions["spin_speed"] ?? "—"),
            "Unresolved Constraints": r.gateDecision.unresolved_constraints.length > 0 ? r.gateDecision.unresolved_constraints.join(", ") : "none",
            "Reasons": r.gateDecision.reasons.join("; ") || "none",
          };

          setResult({
            ...base,
            raw,
            timings,
            gateDecision: r.gateDecision,
            frame: r.frame as unknown as Record<string, unknown>,
            compactWokwi: r.compactWokwi as unknown as Record<string, unknown>,
            rawPredictions: r.rawPredictions,
            adjustedPredictions: r.adjustedPredictions,
            resolvedPredictions: r.resolvedPredictions,
            candidateTrace: r.candidateTrace,
            acceptedCommand: r.commandProposal ?? undefined,
            rawLogits: r.rawLogits,
            tokenization: r.tokenization,
            perHeadConfidences: r.perHeadConfidences,
            ruleTrace: r.ruleTrace as unknown as Record<string, unknown>,
          });

          // Strict Physical Actuation Interlock
          if (r.gateDecision.status === "ACCEPTED" && r.gateDecision.action === "EXECUTE_CYCLE" && r.gateDecision.can_actuate_motor) {
            setSettings(r.settings);
            setDrumRunning(true);
          } else if (r.gateDecision.action === "PAUSE_CYCLE") {
            setDrumRunning(false);
          } else if (r.gateDecision.action === "STOP_CYCLE" || r.gateDecision.action === "CANCEL_CYCLE") {
            setDrumRunning(false);
          } else {
            setDrumRunning(false);
          }
          return;
        } else {
          // ── GGUF / wllama path (unchanged) ─────────────────────────────────
          const { runPc } = await import("@/lib/washer/pc-runtime");
          const r = await runPc(selected!.id, selected!.file, SYSTEM_PROMPT, p, {
            signal: abortRef.current.signal, onToken: setStream, onProgress: setStatus,
          });
          raw = r.text;
          timings = {
            "Time to first token": `${r.firstTokenMs.toFixed(0)} ms`,
            "Total generation": `${r.totalMs.toFixed(0)} ms`,
            "Tokens": String(r.tokens),
            "Throughput": `${(r.tokens / (r.totalMs / 1000)).toFixed(1)} tok/s`,
            "Runtime": "llama.cpp · WebAssembly · this browser",
          };
        }
      } else {
        setStatus("Sending to ESP32-S3…");
        throw new Error("On-device 3D.6 inference is not available. Serial currently provides board diagnostics only; the connected firmware does not implement the versioned structured-command protocol.");
      }
      const parse = parseModelOutput(raw);
      setResult({ ...base, raw, timings, parse });
      // Free-form GGUF output is not accepted as a washer command and never
      // drives the appliance preview. It remains available for diagnostics.
    } catch (e) {
      const msg = (e as Error).name === "AbortError" ? "Generation stopped." : (e as Error).message || String(e);
      setResult({ ...base, raw: stream, error: msg });
    } finally {
      setBusy(false); setStatus(""); abortRef.current = null;
    }
  }

  return (
    <div className="flex min-h-screen flex-col bg-background text-foreground">
      <header className="flex items-center justify-between px-6 py-4 lg:px-8">
        <div className="flex items-baseline gap-3">
          <h1 className="text-[15px] font-semibold tracking-tight">AI Studio</h1>
          <span className="text-[13px] text-muted-foreground">ESP32-S3 · SLM-PROJECT</span>
        </div>
        <TargetSwitch target={target} setTarget={setTarget} />
      </header>

      <main ref={mainRef} className="flex flex-1 overflow-hidden px-4 pb-4 lg:px-6 lg:pb-6">
        {/* ── Left: Models ── */}
        <section className="panel flex flex-col overflow-hidden p-4" style={{ width: `${leftPct}%`, flexShrink: 0 }}>
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-[13px] font-medium text-muted-foreground">Models</h2>
            <Button size="sm" variant="secondary" onClick={() => fileRef.current?.click()} disabled={inspecting}>
              <Plus className="size-3.5" /> {inspecting ? "Reading…" : "Add Model"}
            </Button>
            <input ref={fileRef} type="file" className="hidden" multiple accept=".gguf,.onnx,.tflite,.safetensors,.bin,.pt,.pth" onChange={(e) => { onFiles(e.target.files); e.target.value = ""; }} />
          </div>
          {models.length === 0 ? (
            <button onClick={() => fileRef.current?.click()} className="flex flex-1 flex-col items-center justify-center rounded-xl border border-dashed p-6 text-center text-[13px] text-muted-foreground transition-colors hover:bg-muted">
              <span className="font-medium text-foreground">Choose a model from your computer</span>
              <span className="mt-1">GGUF or washer-BERT ONNX — files never leave your machine.</span>
            </button>
          ) : (
            <ul className="space-y-1.5 overflow-y-auto">
              {models.map((m) => (
                <li key={m.id}>
                  <button onClick={() => setSelectedId(m.id)} className={cn("group w-full rounded-xl px-3 py-2.5 text-left transition-colors", m.id === selectedId ? "bg-secondary" : "hover:bg-muted")}>
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate text-[13px] font-medium">{m.name}</span>
                      <X className="size-3.5 shrink-0 text-muted-foreground opacity-0 group-hover:opacity-100" onClick={(e) => { e.stopPropagation(); setModels((ms) => ms.filter((x) => x.id !== m.id)); if (selectedId === m.id) setSelectedId(null); }} />
                    </div>
                    <div className="mt-0.5 font-mono text-[11px] text-muted-foreground">{m.format.toUpperCase()} · {formatBytes(m.size)}</div>
                  </button>
                </li>
              ))}
            </ul>
          )}
          {selected && (
            <div className="mt-4 space-y-3 border-t pt-4 text-[12px]">
              <Compat icon={<Laptop className="size-3.5" />} title="PC" ok={selected.pcSupported} note={selected.pcNote} />
              <Compat icon={<Cpu className="size-3.5" />} title="ESP32-S3" ok={false} note={selected.esp32Note} />
              <details className="group">
                <summary className="flex cursor-pointer list-none items-center gap-1 text-muted-foreground"><ChevronRight className="size-3 transition-transform group-open:rotate-90" />Technical details</summary>
                <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 font-mono text-[11px]">
                  <dt className="text-muted-foreground">file</dt><dd className="truncate">{selected.file.name}</dd>
                  <dt className="text-muted-foreground">bytes</dt><dd>{selected.size.toLocaleString()}</dd>
                  {selected.gguf && (<>
                    <dt className="text-muted-foreground">gguf</dt><dd>v{selected.gguf.version}</dd>
                    <dt className="text-muted-foreground">arch</dt><dd>{selected.gguf.architecture ?? "—"}</dd>
                    <dt className="text-muted-foreground">tensors</dt><dd>{selected.gguf.tensors}</dd>
                    <dt className="text-muted-foreground">file_type</dt><dd>{selected.gguf.fileType ?? "—"}</dd>
                  </>)}
                </dl>
              </details>
            </div>
          )}
          <div className="mt-auto border-t pt-4">
            <div className="mb-2 flex items-center justify-between">
              <h2 className="text-[13px] font-medium text-muted-foreground">ESP32-S3 board</h2>
              <span className={cn("size-1.5 rounded-full", board ? "bg-success" : "bg-border")} />
            </div>
            {!serialOk ? (
              <p className="text-[12px] text-muted-foreground">USB access needs Chrome or Edge on desktop.</p>
            ) : board ? (
              <div className="space-y-1 text-[12px]">
                <p>{board.model ? `Model: ${board.model}` : "Connected"}</p>
                {board.runtime && <p className="text-muted-foreground">{board.runtime}</p>}
                {board.psram_free != null && <p className="text-muted-foreground">PSRAM free: {formatBytes(board.psram_free)}</p>}
                <Button size="sm" variant="ghost" className="-ml-2" onClick={() => linkRef.current?.disconnect()}>Disconnect</Button>
              </div>
            ) : (
              <Button size="sm" variant="outline" className="w-full" onClick={connectBoard}><Usb className="size-3.5" /> Connect over USB</Button>
            )}
            {boardError && <p className="mt-2 text-[12px] text-destructive">{boardError}</p>}
            {serialLog.length > 0 && (
              <details className="mt-2 text-[11px]">
                <summary className="cursor-pointer text-muted-foreground">Serial log ({serialLog.length})</summary>
                <pre className="mt-1 max-h-32 overflow-auto rounded-lg bg-muted p-2 font-mono">{serialLog.join("\n")}</pre>
              </details>
            )}
          </div>
        </section>

        {/* ── Drag handle 1: left ↔ middle ── */}
        {DragHandle1}

        {/* ── Middle: 3D Washer Stage ── */}
        <section className="panel relative overflow-hidden bg-stage" style={{ width: `${middlePct}%`, flexShrink: 0 }}>
          <Suspense fallback={<div className="grid h-full place-items-center text-[13px] text-muted-foreground">Preparing appliance…</div>}>
            <div className="absolute inset-0"><Washer3D ref={washerRef} settings={settings} running={drumRunning} /></div>
          </Suspense>
          <div className="pointer-events-none absolute inset-x-0 top-0 flex items-start justify-between p-5">
            <div>
              <p className="text-[12px] text-muted-foreground">PC visualization · defaults may be shown</p>
              <p className="text-[17px] font-semibold tracking-tight">{settings ? fmt("program", settings.program) : "No program set"}</p>
            </div>
            <Button size="icon" variant="secondary" className="pointer-events-auto rounded-full" onClick={() => washerRef.current?.resetCamera()} aria-label="Reset camera"><RotateCcw className="size-4" /></Button>
          </div>
          {settings && (
            <div className="pointer-events-none absolute inset-x-0 bottom-0 flex flex-wrap justify-center gap-x-6 gap-y-1 p-5 text-[12px] text-muted-foreground">
              {(Object.keys(FIELD_LABEL) as (keyof WasherSettings)[]).filter((k) => k !== "program").map((k) => (
                <span key={k}>{FIELD_LABEL[k]} <span className="font-medium text-foreground">{fmt(k, settings[k])}</span></span>
              ))}
            </div>
          )}
        </section>

        {/* ── Drag handle 2: middle ↔ right ── */}
        {DragHandle2}

        {/* ── Right: Console ── */}
        <section className="panel flex min-w-0 flex-1 flex-col">
          <div className="flex-1 space-y-5 overflow-auto p-5">
            {!result && !busy && (
              <div>
                <p className="text-[15px] font-medium tracking-tight">What are you washing?</p>
                <p className="mt-1 text-[13px] text-muted-foreground">
                  {target === "pc" ? (selected ? (selected.pcSupported ? `Runs on ${selected.name} in this browser.` : "This model can't run on the PC. Add a GGUF or washer-BERT ONNX file.") : "Add a model to begin.") : board ? "Board diagnostics connected. 3D.6 inference and command dispatch are not implemented by this firmware." : "Connect a board for diagnostics. 3D.6 inference is not available on hardware yet."}
                </p>
                <div className="mt-4 space-y-1.5">
                  {EXAMPLES.map((e) => (
                    <button key={e} onClick={() => setPrompt(e)} className="w-full rounded-xl border px-3 py-2 text-left text-[13px] transition-colors hover:bg-muted">{e}</button>
                  ))}
                </div>
              </div>
            )}
            {(busy || result) && (
              <>
                <div className="ml-8 rounded-2xl bg-secondary px-4 py-2.5 text-[13px]">{result?.prompt ?? prompt}</div>
                {busy && (
                  <div>
                    <p className="text-[12px] text-muted-foreground">{status || "Working…"}</p>
                    {stream && <pre className="mt-2 whitespace-pre-wrap font-mono text-[12px]">{stream}</pre>}
                  </div>
                )}
                {result && <ResultView r={result} />}
              </>
            )}
          </div>
          <div className="border-t p-3">
            <div className="flex items-end gap-2 rounded-2xl border bg-background p-2 focus-within:ring-2 focus-within:ring-ring/30">
              <textarea
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); if (canRun) run(); } }}
                rows={2}
                placeholder="Describe the wash…"
                className="flex-1 resize-none bg-transparent px-2 py-1 text-[14px] outline-none placeholder:text-muted-foreground"
              />
              {busy && target === "pc" ? (
                <Button size="icon" className="rounded-full" onClick={() => abortRef.current?.abort()} aria-label="Stop"><Square className="size-3.5" /></Button>
              ) : (
                <Button size="icon" className="rounded-full" disabled={!canRun} onClick={run} aria-label="Run"><ArrowUp className="size-4" /></Button>
              )}
            </div>
            <p className="mt-2 px-1 text-[11px] text-muted-foreground">Target: {target === "pc" ? "PC reference — ONNX 3D.6 pipeline or GGUF text diagnostics" : "ESP32-S3 — diagnostics only; inference not hardware-validated"}</p>
          </div>
        </section>
      </main>
    </div>
  );
}

function TargetSwitch({ target, setTarget }: { target: Target; setTarget: (t: Target) => void }) {
  return (
    <div className="flex rounded-full bg-secondary p-1 text-[13px]">
      {([["pc", "PC reference", Laptop], ["esp32", "ESP32-S3", Cpu]] as const).map(([k, label, Icon]) => (
        <button key={k} onClick={() => setTarget(k)} className={cn("flex items-center gap-1.5 rounded-full px-3 py-1 transition-all", target === k ? "bg-card shadow-soft" : "text-muted-foreground")}>
          <Icon className="size-3.5" /> {label}
        </button>
      ))}
    </div>
  );
}

function Compat({ icon, title, ok, note }: { icon: ReactNode; title: string; ok: boolean; note: string }) {
  return (
    <div className="flex gap-2">
      <span className={cn("mt-0.5", ok ? "text-success" : "text-muted-foreground")}>{icon}</span>
      <div><p className="font-medium">{title}</p><p className="text-muted-foreground">{note}</p></div>
    </div>
  );
}

function ResultView({ r }: { r: RunResult }) {
  const v = r.validation;
  return (
    <div className="space-y-4">
      <p className="text-[12px] text-muted-foreground">{r.modelName} · {r.target === "pc" ? "PC" : "ESP32-S3"}</p>
      {r.error && <div className="rounded-xl border border-destructive/30 bg-destructive/5 px-3 py-2 text-[13px] text-destructive">{r.error}</div>}
      {!r.error && r.parse && !r.parse.ok && (
        <div className="rounded-xl border border-warning/40 bg-warning/10 px-3 py-2 text-[13px]">{r.parse.error} The washer was not changed.</div>
      )}
      {r.gateDecision && (
        <div className="rounded-xl border p-3 text-[12px] space-y-2">
          <div className="flex items-center justify-between">
            <span className="font-medium text-foreground">Safety Gate Outcome</span>
            <span
              className={cn(
                "rounded-full px-2 py-0.5 text-[11px] font-semibold",
                r.gateDecision.status === "ACCEPTED"
                  ? "bg-success/15 text-success"
                  : r.gateDecision.status === "HELD_FOR_CLARIFICATION"
                    ? "bg-warning/15 text-warning"
                    : "bg-destructive/15 text-destructive",
              )}
            >
              {r.gateDecision.status}
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
            <span className="rounded bg-secondary px-1.5 py-0.5 font-mono">{r.gateDecision.action}</span>
            <span
              className={cn(
                "rounded px-1.5 py-0.5",
                r.gateDecision.can_actuate_motor
                  ? "bg-success/15 text-success font-medium"
                  : "bg-muted text-muted-foreground",
              )}
            >
              PC gate motor result: {r.gateDecision.can_actuate_motor ? "permit candidate" : "denied"}
            </span>
            <span
              className={cn(
                "rounded px-1.5 py-0.5",
                r.gateDecision.can_heat_water
                  ? "bg-success/15 text-success font-medium"
                  : "bg-muted text-muted-foreground",
              )}
            >
              PC gate heater result: {r.gateDecision.can_heat_water ? "permit candidate" : "denied"}
            </span>
          </div>
          {r.gateDecision.reasons.length > 0 && (
            <p className="text-[11px] text-muted-foreground">
              {r.gateDecision.reasons.join("; ")}
            </p>
          )}
          {r.gateDecision.unresolved_constraints.length > 0 && (
            <p className="text-[11px] text-warning">
              Unresolved: {r.gateDecision.unresolved_constraints.join(", ")}
            </p>
          )}
        </div>
      )}
      {r.acceptedCommand && (
        <div>
          <h3 className="mb-2 text-[13px] font-medium">Version 1 command proposal · PC gate</h3>
          <pre className="whitespace-pre-wrap rounded-xl bg-muted p-3 font-mono text-[12px]">{JSON.stringify(r.acceptedCommand, null, 2)}</pre>
          <p className="mt-1 text-[11px] text-muted-foreground">This is a PC-side accepted payload. The board must independently validate it and derive actuator interlocks.</p>
        </div>
      )}
      {v && (
        <div>
          <h3 className="mb-2 text-[13px] font-medium">Validated settings</h3>
          <dl className="divide-y rounded-xl border">
            {(Object.keys(FIELD_LABEL) as (keyof WasherSettings)[]).map((k) => (
              <div key={k} className="flex items-center justify-between px-3 py-2 text-[13px]">
                <dt className="text-muted-foreground">{FIELD_LABEL[k]}</dt>
                <dd className="flex items-center gap-2">
                  {fmt(k, v.settings[k])}
                  {v.sources[k] !== "model" && <span className={cn("text-[11px]", v.sources[k] === "corrected" ? "text-warning" : "text-muted-foreground")}>{v.sources[k]}</span>}
                </dd>
              </div>
            ))}
          </dl>
          {v.issues.length > 0 && (
            <ul className="mt-3 space-y-1 text-[12px]">
              {v.issues.map((i, n) => <li key={n} className="flex gap-2"><span className="mt-1.5 size-1 shrink-0 rounded-full bg-warning" />{i.message}</li>)}
            </ul>
          )}
        </div>
      )}
      <div>
        <h3 className="mb-2 text-[13px] font-medium">{r.rawPredictions ? "Decoded raw model predictions" : "Free-form model response"}</h3>
        <pre className="whitespace-pre-wrap rounded-xl bg-muted p-3 font-mono text-[12px]">{r.raw || "(empty)"}</pre>
      </div>
      {r.adjustedPredictions && <Expand title="Rule-adjusted predictions"><pre className="font-mono">{JSON.stringify(r.adjustedPredictions, null, 2)}</pre></Expand>}
      {r.ruleTrace && <Expand title="Clause-aware rule trace"><pre className="font-mono">{JSON.stringify(r.ruleTrace, null, 2)}</pre></Expand>}
      {r.resolvedPredictions && <Expand title="Resolved candidate intent"><pre className="font-mono">{JSON.stringify(r.resolvedPredictions, null, 2)}</pre></Expand>}
      {r.candidateTrace && <Expand title="Candidate resolver trace"><pre className="font-mono">{JSON.stringify(r.candidateTrace, null, 2)}</pre></Expand>}
      {r.tokenization && <Expand title="Tokenizer output · input IDs, mask and WordPieces"><pre className="font-mono">{JSON.stringify(r.tokenization, null, 2)}</pre></Expand>}
      {r.rawLogits && <Expand title="Raw model logits · all output heads"><pre className="font-mono">{JSON.stringify(r.rawLogits, null, 2)}</pre>{r.perHeadConfidences && <p className="mt-2">Scalar-head argmax confidence: {JSON.stringify(r.perHeadConfidences)}</p>}</Expand>}
      <div className="space-y-1 text-[12px]">
        {r.parse?.ok && <Expand title="Parsed JSON"><pre className="font-mono">{JSON.stringify(r.parse.data, null, 2)}</pre></Expand>}
        {v && <Expand title="Constraints read from your request"><pre className="font-mono">{JSON.stringify(v.constraints, null, 2)}</pre></Expand>}
        {r.timings && <Expand title="Diagnostics"><dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 font-mono">{Object.entries(r.timings).map(([k, val]) => <Fragment key={k}><dt className="text-muted-foreground">{k}</dt><dd>{val}</dd></Fragment>)}</dl></Expand>}
        <Expand title="System prompt"><pre className="whitespace-pre-wrap font-mono">{SYSTEM_PROMPT}</pre></Expand>
      </div>
    </div>
  );
}

function Expand({ title, children }: { title: string; children: ReactNode }) {
  return (
    <details className="group rounded-lg">
      <summary className="flex cursor-pointer list-none items-center gap-1 py-1 text-muted-foreground"><ChevronRight className="size-3 transition-transform group-open:rotate-90" />{title}</summary>
      <div className="mt-1 overflow-auto rounded-lg bg-muted p-3 text-[11px]">{children}</div>
    </details>
  );
}
