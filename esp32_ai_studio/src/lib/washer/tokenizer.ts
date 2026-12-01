// WordPiece tokenizer matching HuggingFace BertTokenizer for Prajjwal1/bert-mini.
// Uses vocabulary loaded from /tokenizer.json.

export const MAX_SEQ_LENGTH = 96;
export const CLS_TOKEN_ID = 101;
export const SEP_TOKEN_ID = 102;
export const PAD_TOKEN_ID = 0;
export const MASK_TOKEN_ID = 103;

interface TokenizerJson {
  model: { vocab: Record<string, number>; max_input_chars_per_word?: number };
  added_tokens?: { id: number; content: string; single_word: boolean; lstrip: boolean; rstrip: boolean; normalized: boolean; special: boolean }[];
}

let vocabCache: Record<string, number> | null = null;
let unkId = 100;
let maxInputCharsPerWord = 100;
export type TokenizerAddedToken = NonNullable<TokenizerJson["added_tokens"]>[number];
type AddedToken = TokenizerAddedToken;
let addedTokens: AddedToken[] = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"].map((content) => ({
  id: 0, content, single_word: false, lstrip: false, rstrip: false, normalized: false, special: true,
}));

export async function loadVocab(customJsonPath: string = "/tokenizer.json"): Promise<Record<string, number>> {
  if (vocabCache) return vocabCache;
  const res = await fetch(customJsonPath);
  if (!res.ok) throw new Error(`Failed to fetch ${customJsonPath}: ${res.status}`);
  const tj: TokenizerJson = await res.json();
  vocabCache = tj.model.vocab;
  unkId = vocabCache["[UNK]"] ?? 100;
  maxInputCharsPerWord = tj.model.max_input_chars_per_word ?? 100;
  addedTokens = tj.added_tokens ?? [];
  return vocabCache;
}

export function setVocab(vocab: Record<string, number>, configuredAddedTokens?: AddedToken[], configuredMaxInputCharsPerWord = 100) {
  vocabCache = vocab;
  unkId = vocab["[UNK]"] ?? 100;
  maxInputCharsPerWord = configuredMaxInputCharsPerWord;
  addedTokens = configuredAddedTokens ?? ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    .filter((content) => vocab[content] !== undefined)
    .map((content) => ({ id: vocab[content]!, content, single_word: false, lstrip: false, rstrip: false, normalized: false, special: true }));
}

/** Check a Unicode code point against BERT's punctuation split rule. */
function isPunctuation(ch: string): boolean {
  const cp = ch.codePointAt(0)!;
  if (
    (cp >= 33 && cp <= 47) ||
    (cp >= 58 && cp <= 64) ||
    (cp >= 91 && cp <= 96) ||
    (cp >= 123 && cp <= 126)
  ) {
    return true;
  }
  // Unicode Punctuation check via regex
  return /\p{P}/u.test(ch);
}

function isChineseChar(cp: number): boolean {
  return (cp >= 0x4e00 && cp <= 0x9fff) || (cp >= 0x3400 && cp <= 0x4dbf) ||
    (cp >= 0x20000 && cp <= 0x2a6df) || (cp >= 0x2a700 && cp <= 0x2b73f) ||
    (cp >= 0x2b740 && cp <= 0x2b81f) || (cp >= 0x2b820 && cp <= 0x2ceaf) ||
    (cp >= 0xf900 && cp <= 0xfaff) || (cp >= 0x2f800 && cp <= 0x2fa1f);
}

/** Basic pre-tokenization matching BERT BasicTokenizer */
function basicTokenize(text: string): string[] {
  // Match the tokenizer.json BertNormalizer settings: clean controls, isolate
  // CJK ideographs, lowercase, and strip combining accents.
  let cleaned = "";
  for (const ch of text) {
    const cp = ch.codePointAt(0)!;
    if (cp === 0 || cp === 0xfffd || ((/\p{Cc}|\p{Cf}/u.test(ch)) && ![9, 10, 13].includes(cp))) continue;
    if (/\s/u.test(ch)) cleaned += " ";
    else if (isChineseChar(cp)) cleaned += ` ${ch} `;
    else cleaned += ch;
  }
  const lower = cleaned.toLowerCase().normalize("NFD").replace(/\p{Mn}/gu, "").trim();
  const tokens: string[] = [];
  let currentToken = "";

  for (const ch of lower) {
    if (/\s/.test(ch)) {
      if (currentToken) {
        tokens.push(currentToken);
        currentToken = "";
      }
    } else if (isPunctuation(ch)) {
      if (currentToken) {
        tokens.push(currentToken);
        currentToken = "";
      }
      tokens.push(ch);
    } else {
      currentToken += ch;
    }
  }

  if (currentToken) {
    tokens.push(currentToken);
  }

  return tokens;
}

export function wordpiece(word: string, vocab: Record<string, number>): number[] {
  if (word in vocab) return [vocab[word]!];
  const chars = Array.from(word);
  if (chars.length > maxInputCharsPerWord) return [unkId];
  const ids: number[] = [];
  let start = 0;
  while (start < chars.length) {
    let end = chars.length;
    let found = -1;
    while (start < end) {
      const sub = (start === 0 ? "" : "##") + chars.slice(start, end).join("");
      if (sub in vocab) {
        found = vocab[sub]!;
        break;
      }
      end--;
    }
    if (found === -1) return [unkId]; // word cannot be tokenized -> [UNK]
    ids.push(found);
    start = end;
  }
  return ids;
}

export function tokenize(
  text: string,
  vocab: Record<string, number>,
): { inputIds: BigInt64Array; attentionMask: BigInt64Array; tokens: string[]; tokenIds: number[] } {
  const ids: number[] = [CLS_TOKEN_ID];
  const words: string[] = [];

  // The tokenizer.json added tokens are literal, case-sensitive matches made
  // before normalization (all five are single_word/lstrip/rstrip=false and
  // normalized=false). Select the earliest occurrence, preferring the longer
  // token if future configured entries ever share a prefix.
  let cursor = 0;
  while (cursor < text.length) {
    let nextAt = -1;
    let nextToken: AddedToken | null = null;
    for (const added of addedTokens) {
      if (added.normalized) continue;
      const at = text.indexOf(added.content, cursor);
      if (at >= 0 && (nextAt < 0 || at < nextAt || (at === nextAt && added.content.length > nextToken!.content.length))) {
        nextAt = at;
        nextToken = added;
      }
    }

    const ordinaryEnd = nextAt < 0 ? text.length : nextAt;
    if (ordinaryEnd > cursor) {
      const ordinaryWords = basicTokenize(text.slice(cursor, ordinaryEnd));
      for (const word of ordinaryWords) {
        words.push(word);
        const wp = wordpiece(word, vocab);
        const remaining = MAX_SEQ_LENGTH - 1 - ids.length;
        if (wp.length > remaining) {
          if (remaining > 0) ids.push(...wp.slice(0, remaining));
          cursor = text.length;
          break;
        }
        ids.push(...wp);
      }
      if (cursor === text.length) break;
    }
    if (nextToken) {
      words.push(nextToken.content);
      const remaining = MAX_SEQ_LENGTH - 1 - ids.length;
      if (remaining <= 0) break;
      ids.push(vocab[nextToken.content] ?? nextToken.id);
      cursor = nextAt + nextToken.content.length;
    } else {
      cursor = text.length;
    }
  }

  ids.push(SEP_TOKEN_ID);

  const inputIds = new BigInt64Array(MAX_SEQ_LENGTH).fill(BigInt(PAD_TOKEN_ID));
  const attentionMask = new BigInt64Array(MAX_SEQ_LENGTH).fill(0n);

  for (let i = 0; i < ids.length; i++) {
    inputIds[i] = BigInt(ids[i]!);
    attentionMask[i] = 1n;
  }

  return { inputIds, attentionMask, tokens: words, tokenIds: ids };
}
