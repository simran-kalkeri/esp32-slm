import { describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { SCALAR_VOCABS, MULTILABEL_VOCABS, CONSTRAINT_VOCABS, OPTIONS_THRESHOLDS, DISABLED_OPTIONS_THRESHOLD } from "@/lib/washer/vocab";
import { NEGATION_PATTERN, PROGRAM_RULES_SPECS } from "@/lib/washer/rules";

const slm = (...parts: string[]) => path.resolve(__dirname, "../../../SLM", ...parts);

describe("Python source contract ↔ browser static contract", () => {
  it("keeps class order and calibration identical to Experiment 3D.6 metadata/config", () => {
    const metadata = JSON.parse(fs.readFileSync(slm("experiments/experiment_3d_4/target_metadata.json"), "utf8"));
    const config = JSON.parse(fs.readFileSync(slm("experiments/experiment_3d_6_revision/config_exp3d_6.json"), "utf8"));
    expect(SCALAR_VOCABS).toEqual(metadata.scalar_vocab);
    expect(MULTILABEL_VOCABS).toEqual(metadata.multilabel_vocab);
    expect(CONSTRAINT_VOCABS).toEqual(metadata.constraint_vocab);
    expect(OPTIONS_THRESHOLDS).toEqual(config.decoding.options_thresholds);
    expect(DISABLED_OPTIONS_THRESHOLD).toBe(config.decoding.disabled_options_threshold);
  });

  it("keeps the TypeScript clause rules identical to the Python rule JSON", () => {
    const rules = JSON.parse(fs.readFileSync(slm("experiments/experiment_4b_3/program_rules_candidate_exp4b_3.json"), "utf8"));
    expect(NEGATION_PATTERN).toBe(rules.negation_pattern);
    const normalized = rules.program_rules.map((rule: { label: string; patterns: string[] }) => [
      rule.label.replace(/^"|"$/g, ""), rule.patterns,
    ]);
    expect(PROGRAM_RULES_SPECS).toEqual(normalized);
  });
});
