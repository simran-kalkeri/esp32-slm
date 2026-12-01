import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { CandidateIntentResolver } from "@/lib/washer/resolver";
import { applyRules } from "@/lib/washer/rules";

const fixturePath = resolve(process.cwd(), "../SLM/experiments/experiment_3d_6_revision/embedded_core/tests/fixtures/candidate_resolver_golden.json");
const fixture = JSON.parse(readFileSync(fixturePath, "utf8")) as {
  cases: { id: string; text: string; raw_predictions: Record<string, unknown>; adjusted_predictions: Record<string, unknown>; rule_trace: Record<string, unknown>; expected: { resolved_predictions: Record<string, unknown>; candidate_trace: Record<string, unknown> } }[];
};

describe("Python / Studio / C++ candidate resolver fixtures", () => {
  it("matches Python adjusted inputs, resolved predictions and candidate diagnostics", () => {
    const resolver = new CandidateIntentResolver();
    for (const c of fixture.cases) {
      const adjusted = applyRules(c.text, c.raw_predictions);
      const ruleTrace = adjusted.ruleTrace as unknown as Record<string, unknown>;
      const actual = resolver.resolve(c.text, c.raw_predictions, adjusted.adjustedPredictions, ruleTrace);
      expect(adjusted.adjustedPredictions, `${c.id}: adjusted`).toEqual(c.adjusted_predictions);
      expect(ruleTrace, `${c.id}: rule trace`).toEqual(c.rule_trace);
      expect(actual.resolved_predictions, `${c.id}: resolved`).toEqual(c.expected.resolved_predictions);
      expect(actual.candidate_trace, `${c.id}: candidate trace`).toEqual(c.expected.candidate_trace);
    }
  });
});
