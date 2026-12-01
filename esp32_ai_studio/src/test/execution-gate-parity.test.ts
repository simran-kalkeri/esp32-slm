import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { CandidateGateAdapter } from "@/lib/washer/candidate-gate-adapter";

const fixturePath = resolve(process.cwd(), "../SLM/experiments/experiment_3d_6_revision/embedded_core/tests/fixtures/execution_gate_golden.json");
const fixture = JSON.parse(readFileSync(fixturePath, "utf8")) as {
  cases: { id: string; text: string; predictions: Record<string, unknown>; expected: Record<string, unknown> }[];
};

describe("Python / Studio / C++ safety gate golden cases", () => {
  it("matches every Python gate decision field", () => {
    const adapter = new CandidateGateAdapter();
    for (const c of fixture.cases) {
      const actual = adapter.validateAndGate(c.text, c.predictions);
      expect(actual, c.id).toEqual(c.expected);
    }
  });
});
