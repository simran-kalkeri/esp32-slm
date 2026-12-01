# ESP32 AI Studio

Browser-based Studio for exploring the washing-machine language-understanding pipeline. This is the **Approach 2** encoder-based application: it runs the Experiment 3D.6 ONNX model in the browser, exposes model and policy diagnostics, and can communicate with compatible ESP32 firmware over Web Serial.

The Studio is a development and reference interface. A browser decision is not firmware authorization, and a successful browser inference does not establish that an ESP32-S3 model artifact or runtime is compatible.

## Features

- Run a user-selected washer-BERT ONNX model locally in the browser using ONNX Runtime Web/WASM.
- Load GGUF models for a separate PC-side text-generation path using wllama/WebAssembly.
- Tokenize washer requests with the checked-in `public/tokenizer.json` asset.
- Inspect decoded predictions, clause-aware rule adjustments, candidate resolution and safety-gate decisions.
- Display structured command proposals and diagnostics separately from accepted settings.
- Connect to compatible ESP32 firmware through the newline-delimited JSON protocol in `src/lib/washer/esp32.ts`.
- Exercise tokenizer, tensor preparation, decoder, rule, resolver, safety-gate and command-protocol contracts with Vitest fixtures.

## Run locally

Requirements: Node.js and npm. From this directory:

```sh
npm ci
npm run dev
```

Then open the local URL printed by Vite. To run the browser-side regression suite and production build:

```sh
npm test
npm run build
```

The browser inference flow expects the compatible Experiment 3D.6 ONNX file to be selected by the user; model weights are not bundled in this repository. GGUF inference likewise requires a user-selected GGUF model. Web Serial is available only in supported browsers and secure contexts.

## Pipeline overview

```text
Request text
  → WordPiece tokenizer (96 positions)
  → ONNX Runtime Web, 31 output heads
  → output decoder
  → clause-aware rules
  → candidate intent resolver
  → execution safety gate
  → accepted structured command proposal
  → optional ESP32 newline-JSON transport
```

Model predictions are proposals. The deterministic gate owns accept/reject/clarification decisions. Firmware must independently validate state and physical interlocks before driving hardware. The Studio's ESP32 status text intentionally reports target compatibility as unverified until matching firmware and hardware validation exist.

## Main source areas

- `src/components/studio/Studio.tsx` — Studio UI and diagnostics.
- `src/lib/washer/tokenizer.ts` and `public/tokenizer.json` — browser tokenizer and its configured asset.
- `src/lib/washer/onnx-runtime.ts` — ONNX session, 31-head inference and post-inference pipeline.
- `src/lib/washer/output-decoder.ts`, `rules.ts`, `resolver.ts`, `gate.ts` — decision stages.
- `src/lib/washer/esp32.ts` and `command-protocol.ts` — firmware transport and structured protocol.
- `src/test/` — unit, parity and contract fixtures.

See the parent repository's `context.md` and `Proposed Architecture.md` for the broader system context. This app folder documents the browser application and does not replace the firmware, model-training or embedded-core projects.
