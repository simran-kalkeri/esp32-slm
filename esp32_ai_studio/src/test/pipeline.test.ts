import { describe, it, expect } from "vitest";
import { applyRules } from "@/lib/washer/rules";
import { CandidateIntentResolver } from "@/lib/washer/resolver";
import { CandidateGateAdapter } from "@/lib/washer/candidate-gate-adapter";
import goldenPipeline from "./fixtures/pipeline_golden.json";

describe("Post-neural Pipeline Parity (TypeScript vs. Python)", () => {
  const resolver = new CandidateIntentResolver();
  const gate = new CandidateGateAdapter();

  for (let i = 0; i < goldenPipeline.length; i++) {
    const item = goldenPipeline[i]!;
    it(`Case ${i + 1}: "${item.query}"`, () => {
      // 1. Rules
      const { adjustedPredictions, ruleTrace } = applyRules(item.query, item.raw_predictions as Record<string, unknown>);
      expect(adjustedPredictions).toEqual(item.adjusted_predictions);

      // 2. Resolver
      const { resolved_predictions, candidate_trace } = resolver.resolve(
        item.query,
        item.raw_predictions as Record<string, unknown>,
        adjustedPredictions,
        ruleTrace as unknown as Record<string, unknown>,
      );
      expect(resolved_predictions).toEqual(item.resolved_predictions);
      expect(candidate_trace).toEqual(item.candidate_trace);

      // 3. Gate
      const decision = gate.validateAndGate(item.query, resolved_predictions);
      expect(decision).toEqual(item.gate_decision);

      // 4. Frame serialization
      const frame = gate.serializeToFrame(decision, resolved_predictions, "test-msg-001");
      expect(frame).toEqual(item.frame);
    });
  }
});
