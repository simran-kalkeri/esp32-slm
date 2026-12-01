import { SCALAR_VOCABS, MULTILABEL_VOCABS, CONSTRAINT_VOCABS, OPTIONS_THRESHOLDS, DISABLED_OPTIONS_THRESHOLD, normScalar } from "./vocab";

export type DecoderTensor = { type: string; dims: readonly number[]; data: ArrayLike<number> };
export type DecodedHeads = { rawPredictions: Record<string, unknown>; rawLogits: Record<string, number[]>; perHeadConfidences: Record<string, number>; intentDistribution: Record<string, number> };

const contract = [
  ...Object.entries(SCALAR_VOCABS), ...Object.entries(MULTILABEL_VOCABS),
  ...Object.entries(CONSTRAINT_VOCABS).map(([name, labels]) => [`constraint::${name}`, labels] as const),
];
const sigmoid = (x: number) => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, x))));
function softmax(x: readonly number[]): number[] {
  const max = Math.max(...x); const e = x.map(v => Math.exp(v - max)); const sum = e.reduce((a, b) => a + b, 0); return e.map(v => v / sum);
}

/** Pure Experiment 3D.6 reference decoder. Input logits are validated before any decoding. */
export function decodeOutputTensors(tensors: Record<string, DecoderTensor>): DecodedHeads {
  const expectedNames = contract.map(([name]) => name);
  if (Object.keys(tensors).length !== expectedNames.length || expectedNames.some(name => !(name in tensors))) throw new Error("Incompatible output head set: expected exactly the 31 Experiment 3D.6 heads.");
  const rawPredictions: Record<string, unknown> = {}; const rawLogits: Record<string, number[]> = {}; const perHeadConfidences: Record<string, number> = {};
  for (const [name, labels] of contract) {
    const t = tensors[name];
    if (!t || t.type !== "float32" || t.dims.length !== 2 || t.dims[0] !== 1 || t.dims[1] !== labels.length || t.data.length !== labels.length) throw new Error(`Incompatible runtime output ${name}: expected float32 [1, ${labels.length}].`);
    const x = Array.from(t.data, Number); if (x.some(v => !Number.isFinite(v))) throw new Error(`Non-finite runtime output ${name}.`); rawLogits[name] = x;
    if (name.startsWith("constraint::") || name in SCALAR_VOCABS) {
      let idx = 0; for (let i = 1; i < x.length; i++) if (x[i]! > x[idx]!) idx = i;
      const value = normScalar(labels[idx]!); const probs = softmax(x); perHeadConfidences[name] = probs[idx]!;
      if (name.startsWith("constraint::")) { if (value !== null) { const constraints = (rawPredictions["constraints"] ?? {}) as Record<string, unknown>; constraints[name.slice(12)] = value; rawPredictions["constraints"] = constraints; } }
      else rawPredictions[name] = value;
      continue;
    }
    rawPredictions[name] = labels.filter((label, i) => sigmoid(x[i]!) >= (name === "disabled_options" ? DISABLED_OPTIONS_THRESHOLD : (OPTIONS_THRESHOLDS[label] ?? 0.35))).slice().sort();
  }
  rawPredictions["constraints"] ??= {};
  const intentProbabilities = softmax(rawLogits["intent"]!);
  const intentDistribution = Object.fromEntries(SCALAR_VOCABS["intent"]!.map((label, i) => [label, intentProbabilities[i]!])) as Record<string, number>;
  return { rawPredictions, rawLogits, perHeadConfidences, intentDistribution };
}
