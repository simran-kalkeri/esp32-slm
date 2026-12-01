// ESP32-S3 hardware inference over USB serial (Web Serial API, Chrome/Edge).
//
// Firmware protocol — newline-delimited JSON at 115200 baud:
//   host → board: {"cmd":"info"}
//   board → host: {"type":"info","model":"…","runtime":"…","psram_free":123}
//   host → board: {"cmd":"infer","id":"…","system":"…","prompt":"…"}
//   board → host: {"type":"token","id":"…","text":"…"}            (optional, streaming)
//   board → host: {"type":"result","id":"…","text":"…","latency_ms":123,"tokens":42}
//   board → host: {"type":"error","id":"…","message":"…"}
// Any non-JSON line is treated as firmware log output.

/* eslint-disable @typescript-eslint/no-explicit-any */
type Listener = (msg: any) => void;

export interface BoardInfo { model?: string; runtime?: string; psram_free?: number; [k: string]: unknown }

export class Esp32Link {
  private port: any = null;
  private writer: WritableStreamDefaultWriter<Uint8Array> | null = null;
  private reader: ReadableStreamDefaultReader<Uint8Array> | null = null;
  private listeners = new Set<Listener>();
  onLog: (line: string) => void = () => {};
  onDisconnect: () => void = () => {};

  static supported() {
    return typeof navigator !== "undefined" && "serial" in navigator;
  }

  get connected() { return !!this.port; }

  async connect(baudRate = 115200) {
    const port = await (navigator as any).serial.requestPort();
    await port.open({ baudRate });
    this.port = port;
    this.writer = port.writable.getWriter();
    this.readLoop();
    (navigator as any).serial.addEventListener?.("disconnect", (e: any) => {
      if (e.target === port || e.port === port) this.cleanup();
    });
  }

  private async readLoop() {
    const dec = new TextDecoder();
    let buf = "";
    try {
      this.reader = this.port.readable.getReader();
      while (true) {
        const { value, done } = await this.reader!.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let i;
        while ((i = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, i).trim();
          buf = buf.slice(i + 1);
          if (!line) continue;
          try {
            const msg = JSON.parse(line);
            this.listeners.forEach((l) => l(msg));
          } catch {
            this.onLog(line);
          }
        }
      }
    } catch (e) {
      this.onLog(`Serial read error: ${(e as Error).message}`);
    } finally {
      this.cleanup();
    }
  }

  private cleanup() {
    if (!this.port) return;
    const p = this.port;
    this.port = null;
    try { this.reader?.releaseLock(); } catch { /* */ }
    try { this.writer?.releaseLock(); } catch { /* */ }
    p.close?.().catch(() => {});
    this.onDisconnect();
  }

  async disconnect() {
    try { await this.reader?.cancel(); } catch { /* */ }
    this.cleanup();
  }

  private async send(obj: unknown) {
    if (!this.writer) throw new Error("ESP32 is not connected.");
    await this.writer.write(new TextEncoder().encode(JSON.stringify(obj) + "\n"));
  }

  private request<T>(obj: Record<string, unknown>, match: (m: any) => "done" | "skip" | "error", timeoutMs: number, onMsg?: Listener) {
    return new Promise<T>((resolve, reject) => {
      const timer = setTimeout(() => { this.listeners.delete(l); reject(new Error(`Board did not respond within ${timeoutMs / 1000}s.`)); }, timeoutMs);
      const l: Listener = (m) => {
        onMsg?.(m);
        const r = match(m);
        if (r === "skip") return;
        clearTimeout(timer); this.listeners.delete(l);
        if (r === "error") reject(new Error(m.message || "Board reported an error.")); else resolve(m);
      };
      this.listeners.add(l);
      this.send(obj).catch((e) => { clearTimeout(timer); this.listeners.delete(l); reject(e); });
    });
  }

  info() {
    return this.request<BoardInfo>({ cmd: "info" }, (m) => (m.type === "info" ? "done" : m.type === "error" ? "error" : "skip"), 4000);
  }

  async infer(system: string, prompt: string, onToken?: (t: string) => void) {
    const id = crypto.randomUUID().slice(0, 8);
    let acc = "";
    const t0 = performance.now();
    const res = await this.request<{ text: string; latency_ms?: number; tokens?: number }>(
      { cmd: "infer", id, system, prompt },
      (m) => (m.id !== id ? "skip" : m.type === "result" ? "done" : m.type === "error" ? "error" : "skip"),
      120000,
      (m) => { if (m.id === id && m.type === "token") { acc += m.text ?? ""; onToken?.(acc); } },
    );
    const roundTrip = performance.now() - t0;
    return { text: res.text ?? acc, deviceMs: res.latency_ms, roundTripMs: roundTrip, tokens: res.tokens };
  }
}
