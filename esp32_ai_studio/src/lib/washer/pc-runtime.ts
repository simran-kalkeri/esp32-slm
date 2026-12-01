// PC reference inference: llama.cpp compiled to WebAssembly (wllama), running in this browser.
// Browser-only — import dynamically.
import { Wllama } from "@wllama/wllama";

const WASM = "https://cdn.jsdelivr.net/npm/@wllama/wllama@3.8.1/esm/wasm/wllama.wasm";

let instance: Wllama | null = null;
let loadedId: string | null = null;

export async function ensureLoaded(id: string, file: File, onProgress?: (msg: string) => void) {
  if (instance && loadedId === id) return instance;
  if (instance) { await instance.exit().catch(() => {}); instance = null; loadedId = null; }
  onProgress?.("Loading model into memory…");
  const w = new Wllama({ default: WASM });
  await w.loadModel([file], { n_ctx: 2048 });
  instance = w; loadedId = id;
  return w;
}

export async function runPc(
  id: string,
  file: File,
  system: string,
  prompt: string,
  opts: { signal?: AbortSignal; onToken?: (text: string) => void; onProgress?: (m: string) => void },
) {
  const w = await ensureLoaded(id, file, opts.onProgress);
  opts.onProgress?.("Generating…");
  const t0 = performance.now();
  let text = "";
  let firstToken: number | null = null;
  let tokens = 0;
  const stream = await w.createChatCompletion({
    messages: [
      { role: "system", content: system },
      { role: "user", content: prompt },
    ],
    temperature: 0,
    max_tokens: 160,
    stream: true,
    ...(opts.signal ? { abortSignal: opts.signal } : {}),
  });
  for await (const chunk of stream) {
    const d = chunk.choices?.[0]?.delta?.content ?? "";
    if (d) {
      if (firstToken === null) firstToken = performance.now() - t0;
      tokens++;
      text += d;
      opts.onToken?.(text);
    }
  }
  const total = performance.now() - t0;
  return { text, totalMs: total, firstTokenMs: firstToken ?? total, tokens };
}
