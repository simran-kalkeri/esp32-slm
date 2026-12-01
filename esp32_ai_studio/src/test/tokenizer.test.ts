import { describe, it, expect } from "vitest";
import { tokenize, setVocab } from "@/lib/washer/tokenizer";
import goldenCases from "./fixtures/tokenizer_golden.json";
import parityGolden from "./fixtures/tokenizer_parity_golden.json";
import tokenizerJson from "../../public/tokenizer.json";

const configuredTokenizer = tokenizerJson as {
  model: { vocab: Record<string, number>; max_input_chars_per_word: number };
  added_tokens: import("@/lib/washer/tokenizer").TokenizerAddedToken[];
};

describe("Tokenizer parity with HuggingFace BertTokenizer", () => {
  setVocab(configuredTokenizer.model.vocab, configuredTokenizer.added_tokens, configuredTokenizer.model.max_input_chars_per_word);

  it("matches HuggingFace BertTokenizer on all 10 golden cases", () => {
    for (const item of goldenCases) {
      const res = tokenize(item.text, configuredTokenizer.model.vocab);
      const actualIds = Array.from(res.inputIds).map(Number);
      const actualMask = Array.from(res.attentionMask).map(Number);

      expect(actualIds).toEqual(item.input_ids);
      expect(actualMask).toEqual(item.attention_mask);
    }
  });

  it("matches shared Python/C++ tokenizer vectors and fixed tensor boundaries", () => {
    const configured = tokenizerJson as {
      model: { vocab: Record<string, number>; type: string; max_input_chars_per_word: number };
      normalizer: unknown;
      pre_tokenizer: { type: string };
      added_tokens: unknown[];
    };
    expect(configured.model.type).toBe("WordPiece");
    expect(configured.model.max_input_chars_per_word).toBe(parityGolden.max_input_chars_per_word);
    expect(configured.pre_tokenizer.type).toBe("BertPreTokenizer");
    expect(configured.normalizer).toEqual(parityGolden.normalizer);
    expect(configured.added_tokens).toEqual(parityGolden.added_tokens);
    expect(Object.keys(configured.model.vocab)).toHaveLength(parityGolden.vocab_size);
    expect(Object.fromEntries(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"].map((token) => [token, configured.model.vocab[token]])))
      .toEqual(parityGolden.special_token_ids);
    for (const item of parityGolden.cases) {
      const result = tokenize(item.text, configured.model.vocab);
      expect(Array.from(result.inputIds, Number), item.id).toEqual(item.input_ids);
      expect(Array.from(result.attentionMask, Number), item.id).toEqual(item.attention_mask);
      expect(item.input_ids).toHaveLength(96);
      expect(item.attention_mask.reduce((sum, bit) => sum + bit, 0), item.id).toBe(item.active_length);
      expect(result.tokenIds, item.id).toEqual(item.active_token_ids);
    }
  });

  it("applies the BertNormalizer accent, CJK and control-character behavior", () => {
    const vocab = configuredTokenizer.model.vocab;
    expect(Array.from(tokenize("café", vocab).inputIds)).toEqual(Array.from(tokenize("cafe", vocab).inputIds));
    expect(tokenize("你好", vocab).tokens).toEqual(["你", "好"]);
    expect(Array.from(tokenize("ab\u0000cd", vocab).inputIds)).toEqual(Array.from(tokenize("abcd", vocab).inputIds));
    expect(tokenize("café", vocab).tokenIds).toEqual([101, 7668, 102]);
    expect(tokenize("你好", vocab).tokenIds).toEqual([101, 100, 100, 102]);
    expect(tokenize("ab\u0000cd", vocab).tokenIds).toEqual([101, 5925, 2094, 102]);
  });
});
