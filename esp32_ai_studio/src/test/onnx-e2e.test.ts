/**
 * ONNX E2E Integration Test — Host-native Vitest execution (Node.js / WASM).
 *
 * Label: HOST-NATIVE VITEST (onnxruntime-node WASM backend), NOT browser execution.
 *
 * The test loads the actual 44.7 MB ONNX model from disk, runs real neural
 * inference through the full 7-stage TypeScript pipeline, and checks that the
 * firmware safety gate produces the correct decision for each scenario.
 *
 * Fix for "file.arrayBuffer is not a function" (Node.js / jsdom):
 *   Node's built-in File (node:buffer) does not implement the browser
 *   File.arrayBuffer() spec. We patch the method to return a proper
 *   ArrayBuffer backed by the raw fs.readFileSync Buffer so that
 *   ensureSession() in onnx-runtime.ts can call file.arrayBuffer().
 */

import { describe, it, expect, beforeAll } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { runOnnx } from "@/lib/washer/onnx-runtime";
import { setVocab } from "@/lib/washer/tokenizer";
import goldenPipeline from "./fixtures/pipeline_golden.json";

// ─── Resolve paths ────────────────────────────────────────────────────────────
// __dirname resolves to esp32_ai_studio/src/test/
const ONNX_PATH = path.resolve(
  __dirname,
  "../../../SLM/experiments/experiment_3d_6_revision/washer_bert_mini_exp3d_6_fp32.onnx",
);
const VOCAB_PATH = path.resolve(__dirname, "../../public/tokenizer.json");

// ─── Build a Node-compatible mock File ───────────────────────────────────────
/**
 * Node's File (from 'node:buffer') does not implement File.arrayBuffer().
 * We create a minimal shim: read the file into a Node Buffer, construct a
 * File object, then patch its arrayBuffer() to return the correctly sliced
 * ArrayBuffer so that onnxruntime-web / onnxruntime-node can consume it.
 */
function makeNodeFile(filePath: string, mimeType = "application/octet-stream"): File {
  const nodeBuffer = fs.readFileSync(filePath);
  const uint8 = new Uint8Array(
    nodeBuffer.buffer,
    nodeBuffer.byteOffset,
    nodeBuffer.byteLength,
  );
  // Construct using Blob-compatible constructor (works in Node 20 + jsdom)
  const file = new File([uint8], path.basename(filePath), { type: mimeType });
  // Patch arrayBuffer() — jsdom/Node File may not expose it or may return a
  // Blob's version that can't be transferred to a WASM heap.
  Object.defineProperty(file, "arrayBuffer", {
    configurable: true,
    writable: true,
    value: () =>
      Promise.resolve(
        nodeBuffer.buffer.slice(
          nodeBuffer.byteOffset,
          nodeBuffer.byteOffset + nodeBuffer.byteLength,
        ),
      ),
  });
  return file;
}

// ─── Suite ───────────────────────────────────────────────────────────────────
describe("ONNX Runtime E2E Inference & Safety Interlocks", () => {
  let mockFile: File;

  beforeAll(() => {
    // 1. Load tokenizer vocab into in-memory cache
    const vocabJson = JSON.parse(fs.readFileSync(VOCAB_PATH, "utf-8"));
    setVocab(vocabJson.model.vocab);

    // 2. Build Node-compatible File shim for the 44.7 MB ONNX model
    mockFile = makeNodeFile(ONNX_PATH);
  }, 120_000); // allow up to 2 min for cold WASM load

  // ── Test 1: Authorized cycle ────────────────────────────────────────────────
  it(
    "loads the actual 44.7 MB ONNX model and executes canonical authorized cycle",
    async () => {
      const query = "Can you run a normal wash at 40°C with a spin speed of 1000 RPM?";
      const res = await runOnnx("test-model-exp3d6", mockFile, query, {});

      expect(res.latencyMs).toBeGreaterThan(0);
      expect(res.gateDecision.status).toBe("ACCEPTED");
      expect(res.gateDecision.action).toBe("EXECUTE_CYCLE");
      expect(res.gateDecision.can_actuate_motor).toBe(true);
      expect(res.gateDecision.can_heat_water).toBe(true);
      // Numeric temperature and spin confirmed
      expect(res.settings.temperature).toBe(40);
      expect(res.settings.spin).toBe(1000);
      expect(res.compactWokwi.can_motor).toBe(true);
      expect(res.compactWokwi.can_heat).toBe(true);
    },
    120_000,
  );

  // ── Test 2: Cold wash — heater strictly denied ─────────────────────────────
  it(
    "strictly denies heating on cold wash",
    async () => {
      const query = "Wash my clothes on delicate cycle with cold water at 400 rpm";
      const res = await runOnnx("test-model-exp3d6", mockFile, query, {});

      expect(res.gateDecision.status).toBe("ACCEPTED");
      expect(res.gateDecision.action).toBe("EXECUTE_CYCLE");
      expect(res.gateDecision.can_actuate_motor).toBe(true);
      expect(res.gateDecision.can_heat_water).toBe(false); // COLD WASH: heater denied
      expect(res.settings.temperature).toBe(0);
      expect(res.settings.spin).toBe(400);
    },
    60_000,
  );

  // ── Test 3: Contradictory temperatures → HELD_FOR_CLARIFICATION ──────────
  it(
    "strictly intercepts contradictory temperatures",
    async () => {
      const query = "Set wash temperature to 30°C and 40°C";
      const res = await runOnnx("test-model-exp3d6", mockFile, query, {});

      expect(res.gateDecision.status).toBe("HELD_FOR_CLARIFICATION");
      expect(res.gateDecision.action).toBe("REQUEST_CLARIFICATION");
      expect(res.gateDecision.can_actuate_motor).toBe(false);
      expect(res.gateDecision.can_heat_water).toBe(false);
      expect(
        res.gateDecision.unresolved_constraints.some((c) =>
          c.includes("contradictory_temperatures"),
        ),
      ).toBe(true);
    },
    60_000,
  );

  // ── Test 4: Out-of-bounds RPM (1600) → REJECTED ──────────────────────────
  it(
    "strictly intercepts out of bounds parameter requests",
    async () => {
      const query = "Run cotton wash at 90°C and 1600 RPM";
      const res = await runOnnx("test-model-exp3d6", mockFile, query, {});

      expect(res.gateDecision.status).toBe("REJECTED");
      expect(res.gateDecision.action).toBe("REJECT_OUT_OF_BOUNDS");
      expect(res.gateDecision.can_actuate_motor).toBe(false);
      expect(res.gateDecision.can_heat_water).toBe(false);
    },
    60_000,
  );

  // ── Test 5: PAUSE and STOP lifecycle interlocks ───────────────────────────
  it(
    "strictly interlocks motor on dedicated PAUSE and STOP commands",
    async () => {
      const pauseRes = await runOnnx("test-model-exp3d6", mockFile, "Pause the wash", {});
      expect(pauseRes.gateDecision.action).toBe("PAUSE_CYCLE");
      expect(pauseRes.gateDecision.can_actuate_motor).toBe(false);

      const stopRes = await runOnnx(
        "test-model-exp3d6",
        mockFile,
        "Stop the cycle immediately",
        {},
      );
      expect(stopRes.gateDecision.action).toBe("STOP_CYCLE");
      expect(stopRes.gateDecision.can_actuate_motor).toBe(false);
    },
    60_000,
  );
});
