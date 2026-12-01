import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { applyRules } from "@/lib/washer/rules";

const fixturePath = resolve(process.cwd(), "../SLM/experiments/experiment_3d_6_revision/embedded_core/tests/fixtures/clause_rules_golden.json");
const fixture = JSON.parse(readFileSync(fixturePath, "utf8")) as {
  cases: { id: string; text: string; raw_predictions: Record<string, unknown>; expected: { adjusted_predictions: Record<string, unknown>; rule_trace: unknown } }[];
};

describe("Python / Studio / C++ clause-aware rule fixtures", () => {
  it("matches Python adjusted predictions and rule traces for every shared case", () => {
    for (const testCase of fixture.cases) {
      const actual = applyRules(testCase.text, testCase.raw_predictions);
      expect(actual.adjustedPredictions, `${testCase.id}: adjusted predictions`).toEqual(testCase.expected.adjusted_predictions);
      expect(actual.ruleTrace, `${testCase.id}: rule trace`).toEqual(testCase.expected.rule_trace);
    }
  });
});
