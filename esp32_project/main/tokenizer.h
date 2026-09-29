/**
 * tokenizer.h
 * ===========
 * Minimal WordPiece tokenizer for ESP32.
 *
 * The full BERT WordPiece tokenizer requires the vocab.txt file.
 * For the pruned 2000-token vocabulary used in this project,
 * we pre-process the vocabulary into a flat C array embedded in Flash.
 *
 * A Python helper script (model/05_generate_vocab_c.py) generates
 * tokenizer_vocab.c from vocab_pruned_tokens.json after Colab export.
 *
 * Tokenization strategy:
 *   1. Lowercase input text
 *   2. Split on whitespace and punctuation
 *   3. For each word: greedy longest-match WordPiece subword segmentation
 *   4. Map each subword to its pruned vocabulary ID
 *   5. Unknown subwords → TOKEN_UNK_ID
 *   6. Truncate to MAX_SEQ_LEN - 2, then wrap with [CLS] and [SEP]
 */

#pragma once

#include <stdint.h>
#include "bert_tiny_config.h"

/**
 * Tokenize a null-terminated UTF-8 string (ASCII subset for embedded use).
 *
 * @param text           Input string
 * @param out_ids        Output token ID array (must be at least MAX_SEQ_LEN elements)
 * @param out_mask       Output attention mask (1 = real token, 0 = padding)
 * @param max_len        Maximum sequence length (should be BERT_MAX_SEQ_LEN)
 * @returns              Actual sequence length (including [CLS] and [SEP])
 */
int tokenizer_encode(
    const char *text,
    int        *out_ids,
    int        *out_mask,
    int         max_len
);

/**
 * Lookup a token string in the pruned vocabulary.
 * Returns the pruned token ID, or TOKEN_UNK_ID if not found.
 */
int tokenizer_lookup(const char *token);

/** Convert a token ID back to its string representation (for debugging). */
const char *tokenizer_id_to_token(int token_id);
