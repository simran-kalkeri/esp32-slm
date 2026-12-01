import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { decodeOutputTensors, type DecoderTensor } from "@/lib/washer/output-decoder";

const fixturePath = resolve(process.cwd(), "../SLM/experiments/experiment_3d_6_revision/embedded_core/tests/fixtures/output_decoder_golden.json");
const fixture = JSON.parse(readFileSync(fixturePath, "utf8")) as {
  heads: { name: string; width: number }[];
  cases: { name: string; logits: Record<string, number[]>; expected: { raw_predictions: Record<string, unknown>; per_head_confidences: Record<string, number>; intent_distribution: Record<string, number> } }[];
};

describe("Experiment 3D.6 output decoder golden parity", () => {
  it("matches Python generated predictions and confidence values on every shared 31-head case", () => {
    expect(fixture.heads).toHaveLength(31);
    for (const testCase of fixture.cases) {
      const tensors: Record<string, DecoderTensor> = Object.fromEntries(fixture.heads.map(h => [h.name, { type: "float32", dims: [1, h.width], data: Float32Array.from(testCase.logits[h.name]!) }]));
      const actual = decodeOutputTensors(tensors);
      expect(actual.rawPredictions, testCase.name).toEqual(testCase.expected.raw_predictions);
      for (const [name, expected] of Object.entries(testCase.expected.intent_distribution)) expect(actual.intentDistribution[name], `${testCase.name}:intent:${name}`).toBeCloseTo(expected, 5);
      for (const [name, expected] of Object.entries(testCase.expected.per_head_confidences)) expect(actual.perHeadConfidences[name], `${testCase.name}:${name}`).toBeCloseTo(expected, 5);
    }
  });

  it("keeps the Python <UNK> class value and rejects malformed or non-finite tensors", () => {
    const testCase = fixture.cases.find(c => c.name === "close_competition_and_unknown")!;
    const valid: Record<string, DecoderTensor> = Object.fromEntries(fixture.heads.map(h => [h.name, { type: "float32", dims: [1, h.width], data: Float32Array.from(testCase.logits[h.name]!) }]));
    expect(decodeOutputTensors(valid).rawPredictions["program_concept"]).toBe("<UNK>");
    const missing = { ...valid }; delete missing["intent"];
    expect(() => decodeOutputTensors(missing)).toThrow(/output head set/i);
    const malformed = { ...valid, ["intent"]: { ...valid["intent"]!, dims: [1, 17] } };
    expect(() => decodeOutputTensors(malformed)).toThrow(/Incompatible runtime output intent/);
    const nonfinite = { ...valid, ["intent"]: { ...valid["intent"]!, data: Float32Array.from([NaN, ...testCase.logits["intent"]!.slice(1)]) } };
    expect(() => decodeOutputTensors(nonfinite)).toThrow(/Non-finite runtime output intent/);
  });
});
