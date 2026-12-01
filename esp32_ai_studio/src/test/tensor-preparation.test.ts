import { describe, expect, it } from "vitest";
import { prepareModelInputs } from "@/lib/washer/onnx-runtime";
import { tokenize, setVocab } from "@/lib/washer/tokenizer";
import tokenizerJson from "../../public/tokenizer.json";
import tokenizerGolden from "./fixtures/tokenizer_parity_golden.json";
import tensorGolden from "./fixtures/tensor_preparation_golden.json";

const configured = tokenizerJson as {
  model: { vocab: Record<string, number>; max_input_chars_per_word: number };
  added_tokens: import("@/lib/washer/tokenizer").TokenizerAddedToken[];
};
setVocab(configured.model.vocab, configured.added_tokens, configured.model.max_input_chars_per_word);

describe("Fixed Experiment 3D.6 model tensor preparation", () => {
  it("matches the shared tokenizer values and ONNX input contract for every golden case", () => {
    expect(tensorGolden.contract.inputs).toEqual([
      { name: "input_ids", dtype: "INT64", shape: [1, 96], layout: "row_major", strides: [96, 1] },
      { name: "attention_mask", dtype: "INT64", shape: [1, 96], layout: "row_major", strides: [96, 1] },
    ]);
    expect(tensorGolden.contract.contiguous).toBe(true);
    expect(tensorGolden.cases.map((c) => c.id)).toEqual(tokenizerGolden.cases.map((c) => c.id));

    for (const item of tokenizerGolden.cases) {
      const tokenized = tokenize(item.text, configured.model.vocab);
      const inputs = prepareModelInputs(tokenized.inputIds, tokenized.attentionMask);
      expect(Object.keys(inputs).sort()).toEqual(["attention_mask", "input_ids"]);
      for (const [name, expected] of [["input_ids", item.input_ids], ["attention_mask", item.attention_mask]] as const) {
        const tensor = inputs[name];
        const source = name === "input_ids" ? tokenized.inputIds : tokenized.attentionMask;
        expect(tensor.type, `${item.id}:${name}`).toBe("int64");
        expect(tensor.dims, `${item.id}:${name}`).toEqual([1, 96]);
        expect(tensor.data, `${item.id}:${name} should wrap the tokenizer buffer without copying`).toBe(source);
        expect(tensor.data, `${item.id}:${name}`).toBeInstanceOf(BigInt64Array);
        expect((tensor.data as BigInt64Array).byteLength, `${item.id}:${name}`).toBe(96 * 8);
        expect(Array.from(tensor.data as BigInt64Array, Number), `${item.id}:${name}`).toEqual(expected);
        expect((tensor.data as BigInt64Array).length, `${item.id}:${name}`).toBe(96);
      }
    }
  });

  it("rejects buffers that do not satisfy the fixed 96-value contract", () => {
    expect(() => prepareModelInputs(new BigInt64Array(95), new BigInt64Array(96))).toThrow(/exactly 96/);
    expect(() => prepareModelInputs(new BigInt64Array(96), new BigInt64Array(97))).toThrow(/exactly 96/);
  });
});
