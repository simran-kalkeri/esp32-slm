import { describe, expect, it } from "vitest";
import { assertWasher3d6Contract } from "@/lib/washer/onnx-runtime";
import { SCALAR_VOCABS, MULTILABEL_VOCABS, CONSTRAINT_VOCABS } from "@/lib/washer/vocab";

function contract() {
  const outputs = [
    ...Object.entries(SCALAR_VOCABS),
    ...Object.entries(MULTILABEL_VOCABS),
    ...Object.entries(CONSTRAINT_VOCABS).map(([name, labels]) => [`constraint::${name}`, labels] as const),
  ];
  return {
    inputNames: ["input_ids", "attention_mask"],
    inputMetadata: Object.fromEntries(["input_ids", "attention_mask"].map((name) => [name, { type: "int64", dimensions: ["batch", 96] }])),
    outputNames: outputs.map(([name]) => name),
    outputMetadata: Object.fromEntries(outputs.map(([name, labels]) => [name, { type: "float32", dimensions: ["batch", labels.length] }])),
  };
}

describe("frozen Experiment 3D.6 ONNX contract", () => {
  it("accepts exactly the two int64 sequence inputs and 31 float32 heads", () => {
    expect(() => assertWasher3d6Contract(contract())).not.toThrow();
  });

  it("rejects a filename-compatible model with a missing head", () => {
    const bad = contract();
    bad.outputNames = bad.outputNames.slice(1);
    expect(() => assertWasher3d6Contract(bad)).toThrow(/expected 31 Experiment 3D\.6 heads/);
  });

  it("rejects incorrect sequence dtype and length", () => {
    const bad = contract();
    bad.inputMetadata.input_ids.type = "int32";
    expect(() => assertWasher3d6Contract(bad)).toThrow(/expected int64/);
  });
});
