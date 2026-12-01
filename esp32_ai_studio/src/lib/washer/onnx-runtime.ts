// ONNX Runtime Web inference for fine-tuned Experiment 3D.6 washer-BERT-mini model.
// Integrates:
// 1. Exact WordPiece tokenization (/tokenizer.json)
// 2. ONNX WASM session creation & 31-head parallel execution
// 3. Calibrated threshold decoding (options per-label & disabled_options 0.80)
// 4. Clause-aware heuristic rule processor (rules.ts)
// 5. Candidate intent resolver & lexical grounding policy (resolver.ts)
// 6. Hardened firmware execution safety gate (gate.ts)
// 7. Structured frame serialization (matching host_serial_bridge & Wokwi contracts)

import * as ort from "onnxruntime-web";
import {
  TEMPERATURES,
  SPINS,
  type Program,
  type Intensity,
  type WasherSettings,
  DEFAULT_SETTINGS,
} from "./schema";
import { loadVocab, tokenize, MAX_SEQ_LENGTH } from "./tokenizer";
import {
  SCALAR_VOCABS,
  MULTILABEL_VOCABS,
  CONSTRAINT_VOCABS,
} from "./vocab";
import { applyRules, type RuleTrace } from "./rules";
import { CandidateIntentResolver } from "./resolver";
import { toWasherCommandV1, type WasherCommandV1 } from "./command-protocol";
import {
  type GateDecision,
  type StructuredFrame,
  type CompactWokwiFrame,
} from "./gate";
import { CandidateGateAdapter } from "./candidate-gate-adapter";
import { decodeOutputTensors, type DecoderTensor } from "./output-decoder";

// ────────────────────────────────────────────────────────────────────────────
// Math utilities
// ────────────────────────────────────────────────────────────────────────────
function nearestIn(v: number, list: readonly number[]): number {
  return list.reduce((a, b) => (Math.abs(b - v) < Math.abs(a - v) ? b : a));
}

// ────────────────────────────────────────────────────────────────────────────
// Session cache
// ────────────────────────────────────────────────────────────────────────────
let session: ort.InferenceSession | null = null;
let sessionFileId: string | null = null;

async function ensureSession(
  id: string,
  file: File,
  onProgress?: (m: string) => void,
): Promise<ort.InferenceSession> {
  if (session && sessionFileId === id) return session;
  if (session) {
    session = null;
    sessionFileId = null;
  }
  onProgress?.("Loading ONNX model into WASM runtime…");
  const arrayBuffer = await file.arrayBuffer();
  // Wrap in Uint8Array: accepted by onnxruntime-common in both browser and Node
  // environments (plain ArrayBuffer can fail instanceof checks across realms).
  const buf = new Uint8Array(arrayBuffer);
  const s = await ort.InferenceSession.create(buf, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  assertWasher3d6Contract(s);
  session = s;
  sessionFileId = id;
  return s;
}

type TensorMeta = { type: string; dimensions: (number | string)[] };

/** Reject ONNX files that only happen to have a washer/BERT-looking filename. */
export function assertWasher3d6Contract(sess: Pick<ort.InferenceSession, "inputNames" | "outputNames"> & { inputMetadata?: Record<string, TensorMeta>; outputMetadata?: Record<string, TensorMeta> }): void {
  const inputs = sess.inputNames;
  if (inputs.length !== 2 || !inputs.includes("input_ids") || !inputs.includes("attention_mask")) {
    throw new Error(`Incompatible ONNX inputs: expected input_ids and attention_mask, received ${inputs.join(", ") || "none"}.`);
  }
  // ONNX Runtime Web does not expose inputMetadata consistently across its
  // browser and Node WASM backends. Supplied tensors are int64 [1,96]; runtime
  // validation at session.run enforces the model's input contract.
  const inputMeta = sess.inputMetadata;
  if (inputMeta) for (const name of inputs) {
    const meta = inputMeta[name];
    if (meta && (meta.type !== "int64" || meta.dimensions.length !== 2 || meta.dimensions[1] !== MAX_SEQ_LENGTH)) {
      throw new Error(`Incompatible ONNX input ${name}: expected int64 [batch, ${MAX_SEQ_LENGTH}].`);
    }
  }

  const expected = [
    ...Object.keys(SCALAR_VOCABS),
    ...Object.keys(MULTILABEL_VOCABS),
    ...Object.keys(CONSTRAINT_VOCABS).map((name) => `constraint::${name}`),
  ].sort();
  const actual = [...sess.outputNames].sort();
  if (actual.length !== 31 || actual.join("\0") !== expected.join("\0")) {
    throw new Error(`Incompatible ONNX output heads: expected 31 Experiment 3D.6 heads; received ${actual.length}.`);
  }
  const outputMeta = sess.outputMetadata;
  const widths: Record<string, number> = {
    ...Object.fromEntries(Object.entries(SCALAR_VOCABS).map(([name, labels]) => [name, labels.length])),
    ...Object.fromEntries(Object.entries(MULTILABEL_VOCABS).map(([name, labels]) => [name, labels.length])),
    ...Object.fromEntries(Object.entries(CONSTRAINT_VOCABS).map(([name, labels]) => [`constraint::${name}`, labels.length])),
  };
  for (const name of expected) {
    const meta = outputMeta?.[name];
    if (meta && (meta.type !== "float32" || meta.dimensions.length !== 2 || meta.dimensions[1] !== widths[name])) {
      throw new Error(`Incompatible ONNX output ${name}: expected float32 [batch, ${widths[name]}].`);
    }
  }
}

function validateRuntimeOutputs(outputs: Record<string, ort.Tensor>): void {
  for (const [name, labels] of [
    ...Object.entries(SCALAR_VOCABS), ...Object.entries(MULTILABEL_VOCABS),
    ...Object.entries(CONSTRAINT_VOCABS).map(([key, values]) => [`constraint::${key}`, values] as const),
  ]) {
    const tensor = outputs[name];
    if (!tensor || tensor.type !== "float32" || tensor.dims.length !== 2 || tensor.dims[0] !== 1 || tensor.dims[1] !== labels.length) {
      throw new Error(`Incompatible runtime output ${name}: expected float32 [1, ${labels.length}].`);
    }
  }
}

// ────────────────────────────────────────────────────────────────────────────
// Public Types & Interfaces
// ────────────────────────────────────────────────────────────────────────────
export interface OnnxResult {
  settings: WasherSettings;
  gateDecision: GateDecision;
  frame: StructuredFrame;
  compactWokwi: CompactWokwiFrame;
  rawPredictions: Record<string, unknown>;
  rawLogits: Record<string, number[]>;
  perHeadConfidences: Record<string, number>;
  intentDistribution: Record<string, number>;
  tokenization: { input_ids: number[]; attention_mask: number[]; wordpiece_tokens: string[] };
  adjustedPredictions: Record<string, unknown>;
  resolvedPredictions: Record<string, unknown>;
  ruleTrace: RuleTrace;
  candidateTrace: Record<string, unknown>;
  commandProposal: WasherCommandV1 | null;
  latencyMs: number;
}

const resolver = new CandidateIntentResolver();
const gate = new CandidateGateAdapter();

/** Wrap tokenizer buffers as the frozen ONNX input contract without re-copying. */
export function prepareModelInputs(
  inputIds: BigInt64Array,
  attentionMask: BigInt64Array,
): { input_ids: ort.Tensor; attention_mask: ort.Tensor } {
  if (inputIds.length !== MAX_SEQ_LENGTH || attentionMask.length !== MAX_SEQ_LENGTH) {
    throw new Error(`Model inputs must both contain exactly ${MAX_SEQ_LENGTH} int64 values.`);
  }
  return {
    input_ids: new ort.Tensor("int64", inputIds, [1, MAX_SEQ_LENGTH]),
    attention_mask: new ort.Tensor("int64", attentionMask, [1, MAX_SEQ_LENGTH]),
  };
}

// ────────────────────────────────────────────────────────────────────────────
// Main inference entry point
// ────────────────────────────────────────────────────────────────────────────
export async function runOnnx(
  id: string,
  file: File,
  prompt: string,
  opts: { onProgress?: (m: string) => void; messageId?: string },
): Promise<OnnxResult> {
  // 1. Load Vocab and ONNX Session in parallel
  opts.onProgress?.("Loading vocabulary and ONNX runtime…");
  const [vocab, sess] = await Promise.all([
    loadVocab(),
    ensureSession(id, file, opts.onProgress),
  ]);

  // 2. Tokenize input matching BERT WordPiece
  opts.onProgress?.("Tokenizing input text…");
  const { inputIds, attentionMask } = tokenize(prompt, vocab);
  const activeLength = Array.from(attentionMask).reduce((count, value) => count + Number(value), 0);
  const inverseVocab = new Array<string>(Object.keys(vocab).length);
  for (const [piece, id] of Object.entries(vocab)) inverseVocab[id] = piece;
  const tokenization = {
    input_ids: Array.from(inputIds, Number),
    attention_mask: Array.from(attentionMask, Number),
    wordpiece_tokens: Array.from(inputIds.slice(0, activeLength), Number).map((id) => inverseVocab[id] ?? "[UNK]"),
  };

  const modelInputs = prepareModelInputs(inputIds, attentionMask);

  // 3. Run ONNX WebAssembly Forward Pass
  opts.onProgress?.("Running neural forward pass…");
  const t0 = performance.now();
  const results = await sess.run(modelInputs);
  validateRuntimeOutputs(results);
  const latencyMs = performance.now() - t0;

  // 4. Canonical Experiment 3D.6 output decoding.
  opts.onProgress?.("Decoding multi-task classification heads…");
  const decoded = decodeOutputTensors(results as unknown as Record<string, DecoderTensor>);
  const { rawPredictions, rawLogits, perHeadConfidences, intentDistribution } = decoded;
  // 5. Clause-aware Heuristic Rule Engine
  opts.onProgress?.("Applying heuristic rules & clause analysis…");
  const { adjustedPredictions, ruleTrace } = applyRules(prompt, rawPredictions);

  // 6. Candidate Intent Resolver & Lexical Grounding Policy
  opts.onProgress?.("Resolving intent & validating lexical grounding…");
  const { resolved_predictions: resolvedPredictions, candidate_trace: candidateTrace } =
    resolver.resolve(prompt, rawPredictions, adjustedPredictions, ruleTrace as unknown as Record<string, unknown>);

  // 7. Hardened Firmware Execution Safety Gate
  opts.onProgress?.("Evaluating firmware safety gate interlocks…");
  const gateDecision = gate.validateAndGate(prompt, resolvedPredictions);

  // 8. Structured Frame Serialization
  const messageId = opts.messageId ?? `cmd-studio-${Date.now()}`;
  const frame = gate.serializeToFrame(gateDecision, resolvedPredictions, messageId);
  const compactWokwi = gate.serializeToCompactWokwi(gateDecision, resolvedPredictions);
  const commandProposal = toWasherCommandV1(gateDecision, messageId);

  // 9. Map to Studio WasherSettings
  const progClean = String(resolvedPredictions["program_concept"] || "").toLowerCase();
  const programMap: Record<string, Program> = {
    cotton: "cotton",
    delicates: "delicates",
    delicate: "delicates",
    gentle: "delicates",
    wool: "wool",
    synthetic: "synthetics",
    synthetics: "synthetics",
    mixed: "mixed",
    normal: "mixed",
    heavy: "mixed",
    jeans: "mixed",
    quick: "quick",
    eco: "eco",
  };
  const program = programMap[progClean] ?? DEFAULT_SETTINGS.program;

  let temperature = DEFAULT_SETTINGS.temperature;
  const rawTemp = resolvedPredictions["temperature"];
  if (rawTemp !== null && rawTemp !== undefined) {
    if (rawTemp === "COLD") temperature = 0;
    else if (rawTemp === "WARM") temperature = 40;
    else if (typeof rawTemp === "number") temperature = nearestIn(rawTemp, TEMPERATURES);
  }

  let spin = DEFAULT_SETTINGS.spin;
  const rawSpin = resolvedPredictions["spin_speed"];
  if (rawSpin !== null && rawSpin !== undefined) {
    if (rawSpin === "LOW") spin = 400;
    else if (rawSpin === "MEDIUM" || rawSpin === "MED") spin = 800;
    else if (rawSpin === "HIGH") spin = 1200;
    else if (typeof rawSpin === "number") spin = nearestIn(rawSpin, SPINS);
  }

  const soilRaw = String(resolvedPredictions["soil_level"] || "").toLowerCase();
  const intensity: Intensity =
    soilRaw === "heavy" ? "intensive" : soilRaw === "light" ? "gentle" : "normal";

  const optionsActive = (resolvedPredictions["options"] as string[]) || [];
  const disActive = (resolvedPredictions["disabled_options"] as string[]) || [];

  const prewash = !disActive.includes("PREWASH") && optionsActive.includes("PREWASH");
  const extraRinse = !disActive.includes("EXTRA_RINSE") && optionsActive.includes("EXTRA_RINSE");

  const settings: WasherSettings = {
    program,
    temperature,
    spin,
    intensity,
    prewash,
    extraRinse,
  };

  return {
    settings,
    gateDecision,
    frame,
    compactWokwi,
    rawPredictions,
    rawLogits,
    perHeadConfidences,
    intentDistribution,
    tokenization,
    adjustedPredictions,
    resolvedPredictions,
    ruleTrace,
    candidateTrace,
    commandProposal,
    latencyMs,
  };
}
