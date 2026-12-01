import { describe, it, expect, beforeAll } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { runOnnx } from "@/lib/washer/onnx-runtime";
import { setVocab } from "@/lib/washer/tokenizer";

const ONNX_PATH = path.resolve(
  __dirname,
  "../../../SLM/experiments/experiment_3d_6_revision/washer_bert_mini_exp3d_6_fp32.onnx",
);
const VOCAB_PATH = path.resolve(__dirname, "../../public/tokenizer.json");

function makeNodeFile(filePath: string): File {
  const nodeBuffer = fs.readFileSync(filePath);
  const uint8 = new Uint8Array(nodeBuffer.buffer, nodeBuffer.byteOffset, nodeBuffer.byteLength);
  const file = new File([uint8], path.basename(filePath), { type: "application/octet-stream" });
  Object.defineProperty(file, "arrayBuffer", {
    configurable: true,
    writable: true,
    value: () => Promise.resolve(nodeBuffer.buffer.slice(nodeBuffer.byteOffset, nodeBuffer.byteOffset + nodeBuffer.byteLength)),
  });
  return file;
}

describe("Compare 5 Queries in TypeScript Browser Pipeline", () => {
  let mockFile: File;

  beforeAll(() => {
    const vocabJson = JSON.parse(fs.readFileSync(VOCAB_PATH, "utf-8"));
    setVocab(vocabJson.model.vocab);
    mockFile = makeNodeFile(ONNX_PATH);
  });

  const queries = [
    "Wash my cotton clothes at 40°C, use a gentle cycle, and do not enable pre-wash.",
    "My clothes are very much dirty, need an intense wash.",
    "Heavily soiled towels at 60 degrees with pre-wash and an extra rinse.",
    "Set wash temperature to 30 degrees and 40 degrees.",
    "Quick wash with cold water, 800 RPM."
  ];

  for (let i = 0; i < queries.length; i++) {
    const q = queries[i]!;
    it(`Query ${i + 1}: ${q}`, async () => {
      const res = await runOnnx("exp3d6", mockFile, q, {});
      console.log(`\n========================================`);
      console.log(`TS QUERY ${i + 1}: ${q}`);
      console.log(`RAW: intent=${res.rawPredictions?.["intent"]}, prog=${res.rawPredictions?.["program_concept"]}, temp=${res.rawPredictions?.["temperature"]}, spin=${res.rawPredictions?.["spin_speed"]}, soil=${res.rawPredictions?.["soil_level"]}, opts=${JSON.stringify(res.rawPredictions?.["options"])}, dis=${JSON.stringify(res.rawPredictions?.["disabled_options"])}`);
      console.log(`ADJ: intent=${res.adjustedPredictions?.["intent"]}, prog=${res.adjustedPredictions?.["program_concept"]}, opts=${JSON.stringify(res.adjustedPredictions?.["options"])}`);
      console.log(`RESOLVED: intent=${res.resolvedPredictions?.["intent"]}, prog=${res.resolvedPredictions?.["program_concept"]}, temp=${res.resolvedPredictions?.["temperature"]}, spin=${res.resolvedPredictions?.["spin_speed"]}, soil=${res.resolvedPredictions?.["soil_level"]}, opts=${JSON.stringify(res.resolvedPredictions?.["options"])}, dis=${JSON.stringify(res.resolvedPredictions?.["disabled_options"])}, unresolved=${JSON.stringify(res.resolvedPredictions?.["unresolved_constraints"])}`);
      console.log(`GATE: status=${res.gateDecision.status}, action=${res.gateDecision.action}, motor=${res.gateDecision.can_actuate_motor}, heat=${res.gateDecision.can_heat_water}`);
      console.log(`DISPATCHED: ${JSON.stringify(res.gateDecision.dispatched_payload)}`);
      console.log(`SETTINGS: prog=${res.settings.program}, temp=${res.settings.temperature}, spin=${res.settings.spin}, intensity=${res.settings.intensity}, prewash=${res.settings.prewash}, extraRinse=${res.settings.extraRinse}`);
      console.log(`REASONS: ${JSON.stringify(res.gateDecision.reasons)}`);
      console.log(`COMPACT_WOKWI: ${JSON.stringify(res.compactWokwi)}`);
    }, 60000);
  }
});
