import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { File } from "node:buffer";
import { runOnnx } from "@/lib/washer/onnx-runtime";
import { setVocab } from "@/lib/washer/tokenizer";
import golden from "./fixtures/pipeline_reference_golden.json";

const ONNX_PATH = path.resolve(__dirname, "../../../SLM/experiments/experiment_3d_6_revision/washer_bert_mini_exp3d_6_fp32.onnx");
const VOCAB_PATH = path.resolve(__dirname, "../../public/tokenizer.json");

function makeFile(filePath: string): File {
  const bytes = fs.readFileSync(filePath);
  const view = new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const file = new File([view], path.basename(filePath), { type: "application/octet-stream" });
  Object.defineProperty(file, "arrayBuffer", {
    value: () => Promise.resolve(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength)),
  });
  return file;
}

function expectClose(actual: number[], expected: number[], tolerance = 1e-4) {
  expect(actual.length).toBe(expected.length);
  let maxError = 0;
  for (let i = 0; i < actual.length; i++) maxError = Math.max(maxError, Math.abs(actual[i]! - expected[i]!));
  expect(maxError).toBeLessThanOrEqual(tolerance);
}

describe("Frozen Python PyTorch ↔ browser ONNX complete pipeline parity", () => {
  let modelFile: File;

  beforeAll(() => {
    const tokenizerJson = JSON.parse(fs.readFileSync(VOCAB_PATH, "utf8"));
    setVocab(tokenizerJson.model.vocab);
    modelFile = makeFile(ONNX_PATH);
  }, 120_000);

  for (const item of golden.cases) {
    it(`${item.id}: tokenizer, logits, decoding, rules, resolver, gate and command`, async () => {
      const actual = await runOnnx(item.id, modelFile, item.query, { messageId: item.id });
      expect(actual.tokenization).toEqual(item.tokenization);

      expect(Object.keys(actual.rawLogits).sort()).toEqual(Object.keys(item.raw_logits).sort());
      for (const head of Object.keys(item.raw_logits)) {
        expectClose(actual.rawLogits[head]!, item.raw_logits[head]!);
      }
      for (const [head, confidence] of Object.entries(item.per_head_confidences)) {
        expect(actual.perHeadConfidences[head]).toBeCloseTo(confidence, 5);
      }

      expect(actual.rawPredictions).toEqual(item.raw_predictions);
      expect(actual.adjustedPredictions).toEqual(item.adjusted_predictions);
      expect(actual.ruleTrace).toEqual(item.rule_trace);
      expect(actual.resolvedPredictions).toEqual(item.resolved_predictions);
      expect(actual.candidateTrace).toEqual(item.candidate_trace);
      expect(actual.gateDecision).toEqual(item.gate_decision);
      expect(actual.commandProposal).toEqual(item.command_proposal);
    }, 120_000);
  }
});
