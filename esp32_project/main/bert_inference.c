/**
 * bert_inference.c
 * ================
 * BERT-Tiny Transformer Encoder inference engine for ESP32.
 *
 * Weight layout in Flash binary (bert_tiny_int4.bin):
 *   All tensors are stored sequentially, INT4 packed (2 values/byte).
 *   The exact byte offsets are read from bert_tiny_metadata.json (exported by Colab).
 *   For now, the offsets below are PLACEHOLDER values — they will be replaced
 *   by the actual values from your Colab export's bert_tiny_metadata.json.
 *
 *   HOW TO UPDATE OFFSETS:
 *     After running Colab, open model/exports/bert_tiny_metadata.json and
 *     update the WEIGHT_OFFSET_* defines and SCALE_* defines in this file.
 *     A Python helper script (model/04_generate_c_offsets.py) can do this automatically.
 *
 * SRAM Budget (seq_len=32, hidden=128, ffn=512):
 *   hidden states  : 2 * 32 * 128 * 4 = 32 KB
 *   Q, K, V, attn  : 4 * 32 * 128 * 4 = 65 KB
 *   FFN intermediate: 32 * 512 * 4 = 65 KB  ← largest single buffer
 *   TOTAL PEAK     : ~100 KB  (well within 168 KB contiguous limit)
 */

#include "bert_inference.h"
#include "int4_ops.h"
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "esp_log.h"
#include "freertos/FreeRTOS.h"

static const char *TAG = "BERT";

/* ─────────────────────────────────────────────────────────────────────
 * WEIGHT OFFSETS IN INT4 BINARY
 * These must match the output of your Colab bert_tiny_metadata.json
 * Replace the 0 placeholders with actual values after Colab export.
 *
 * Quick reference for the tensor naming convention from HuggingFace:
 *   encoder.embeddings.word_embeddings.weight         → token embeddings
 *   encoder.embeddings.position_embeddings.weight     → position embeddings
 *   encoder.embeddings.token_type_embeddings.weight   → token type embeddings
 *   encoder.embeddings.LayerNorm.weight/bias
 *   encoder.encoder.layer.N.attention.self.query.weight/bias
 *   encoder.encoder.layer.N.attention.self.key.weight/bias
 *   encoder.encoder.layer.N.attention.self.value.weight/bias
 *   encoder.encoder.layer.N.attention.output.dense.weight/bias
 *   encoder.encoder.layer.N.attention.output.LayerNorm.weight/bias
 *   encoder.encoder.layer.N.intermediate.dense.weight/bias
 *   encoder.encoder.layer.N.output.dense.weight/bias
 *   encoder.encoder.layer.N.output.LayerNorm.weight/bias
 *   encoder.pooler.dense.weight/bias
 *   classifier.weight/bias
 * ──────────────────────────────────────────────────────────────────── */

/* NOTE: All offsets and scales are set to 0 as placeholders.
 * Run model/04_generate_c_offsets.py after Colab export to fill these in. */
#define SCALE_EMBED_WORD        1.0f
#define SCALE_EMBED_POS         1.0f
#define OFFSET_EMBED_WORD       0
#define OFFSET_EMBED_POS        0
#define OFFSET_EMBED_NORM_W     0
#define OFFSET_EMBED_NORM_B     0

/* Per-layer weight offsets (layer 0 and layer 1) */
#define OFFSET_L0_ATTN_Q_W      0
#define OFFSET_L0_ATTN_Q_B      0
#define SCALE_L0_ATTN_Q         1.0f
#define OFFSET_L0_ATTN_K_W      0
#define OFFSET_L0_ATTN_K_B      0
#define SCALE_L0_ATTN_K         1.0f
#define OFFSET_L0_ATTN_V_W      0
#define OFFSET_L0_ATTN_V_B      0
#define SCALE_L0_ATTN_V         1.0f
#define OFFSET_L0_ATTN_O_W      0
#define OFFSET_L0_ATTN_O_B      0
#define SCALE_L0_ATTN_O         1.0f
#define OFFSET_L0_ATN_NORM_W    0
#define OFFSET_L0_ATN_NORM_B    0
#define OFFSET_L0_FFN1_W        0
#define OFFSET_L0_FFN1_B        0
#define SCALE_L0_FFN1           1.0f
#define OFFSET_L0_FFN2_W        0
#define OFFSET_L0_FFN2_B        0
#define SCALE_L0_FFN2           1.0f
#define OFFSET_L0_FFN_NORM_W    0
#define OFFSET_L0_FFN_NORM_B    0

#define OFFSET_L1_ATTN_Q_W      0
#define OFFSET_L1_ATTN_Q_B      0
#define SCALE_L1_ATTN_Q         1.0f
#define OFFSET_L1_ATTN_K_W      0
#define OFFSET_L1_ATTN_K_B      0
#define SCALE_L1_ATTN_K         1.0f
#define OFFSET_L1_ATTN_V_W      0
#define OFFSET_L1_ATTN_V_B      0
#define SCALE_L1_ATTN_V         1.0f
#define OFFSET_L1_ATTN_O_W      0
#define OFFSET_L1_ATTN_O_B      0
#define SCALE_L1_ATTN_O         1.0f
#define OFFSET_L1_ATN_NORM_W    0
#define OFFSET_L1_ATN_NORM_B    0
#define OFFSET_L1_FFN1_W        0
#define OFFSET_L1_FFN1_B        0
#define SCALE_L1_FFN1           1.0f
#define OFFSET_L1_FFN2_W        0
#define OFFSET_L1_FFN2_B        0
#define SCALE_L1_FFN2           1.0f
#define OFFSET_L1_FFN_NORM_W    0
#define OFFSET_L1_FFN_NORM_B    0

#define OFFSET_POOLER_W         0
#define OFFSET_POOLER_B         0
#define SCALE_POOLER            1.0f
#define OFFSET_CLASSIFIER_W     0
#define OFFSET_CLASSIFIER_B     0
#define SCALE_CLASSIFIER        1.0f

/* Embedding scale = 1/(7.0 * max_abs_in_embedding) — set after Colab export */

/* ─────────────────────────────────────────────────────────────────────
 * Layer Normalization
 * ──────────────────────────────────────────────────────────────────── */
void bert_layer_norm(float *vec, const float *gamma, const float *beta, int dim, float eps)
{
    /* Compute mean */
    float mean = 0.0f;
    for (int i = 0; i < dim; i++) mean += vec[i];
    mean /= dim;

    /* Compute variance */
    float var = 0.0f;
    for (int i = 0; i < dim; i++) {
        float d = vec[i] - mean;
        var += d * d;
    }
    var /= dim;

    /* Normalize and scale */
    float inv_std = 1.0f / sqrtf(var + eps);
    for (int i = 0; i < dim; i++) {
        vec[i] = gamma[i] * (vec[i] - mean) * inv_std + beta[i];
    }
}

/* ─────────────────────────────────────────────────────────────────────
 * Softmax (in-place, numerically stable)
 * ──────────────────────────────────────────────────────────────────── */
void bert_softmax(float *vec, int len)
{
    float max_val = vec[0];
    for (int i = 1; i < len; i++) if (vec[i] > max_val) max_val = vec[i];

    float sum = 0.0f;
    for (int i = 0; i < len; i++) {
        vec[i] = expf(vec[i] - max_val);
        sum += vec[i];
    }
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < len; i++) vec[i] *= inv_sum;
}

/* ─────────────────────────────────────────────────────────────────────
 * Embedding Lookup
 * Reads token and position embeddings from Flash (INT4 packed)
 * and writes dequantized FP32 into ctx->hidden.
 * ──────────────────────────────────────────────────────────────────── */
void bert_embedding_lookup(BertContext *ctx, const uint8_t *flash_weights)
{
    int seq_len = ctx->seq_len;
    int hidden  = BERT_HIDDEN_SIZE;

    /* Temp buffer for one row of embedding (128 floats = 512 bytes) */
    static float token_emb_row[BERT_HIDDEN_SIZE];
    static float pos_emb_row[BERT_HIDDEN_SIZE];

    for (int pos = 0; pos < seq_len; pos++) {
        int token_id = ctx->input_ids[pos];

        /* Token embedding: row = token_id, cols = hidden_size (128)
         * INT4 packed size per row = ceil(128/2) = 64 bytes
         * Byte offset in Flash: OFFSET_EMBED_WORD + token_id * 64
         */
        int row_bytes  = (hidden + 1) / 2;
        size_t tok_off = OFFSET_EMBED_WORD + (size_t)token_id * row_bytes;
        int4_unpack_dequantize(flash_weights + tok_off, hidden, SCALE_EMBED_WORD, token_emb_row);

        /* Position embedding: row = pos */
        size_t pos_off = OFFSET_EMBED_POS + (size_t)pos * row_bytes;
        int4_unpack_dequantize(flash_weights + pos_off, hidden, SCALE_EMBED_POS, pos_emb_row);

        /* Sum token + position (token type embedding = 0 for single-segment) */
        for (int h = 0; h < hidden; h++) {
            ctx->hidden[pos][h] = token_emb_row[h] + pos_emb_row[h];
        }
    }

    /* Apply embedding LayerNorm to all positions
     * gamma and beta are FP32 (small enough to store directly) */
    static float emb_norm_gamma[BERT_HIDDEN_SIZE];
    static float emb_norm_beta[BERT_HIDDEN_SIZE];
    int4_unpack_dequantize(flash_weights + OFFSET_EMBED_NORM_W, hidden, 1.0f, emb_norm_gamma);
    int4_unpack_dequantize(flash_weights + OFFSET_EMBED_NORM_B, hidden, 1.0f, emb_norm_beta);

    for (int pos = 0; pos < seq_len; pos++) {
        bert_layer_norm(ctx->hidden[pos], emb_norm_gamma, emb_norm_beta, hidden, 1e-12f);
    }
}

/* ─────────────────────────────────────────────────────────────────────
 * Self-Attention
 * Multi-head attention with 2 heads, head_dim=64.
 * ──────────────────────────────────────────────────────────────────── */
void bert_self_attention(BertContext *ctx, const uint8_t *flash_weights, int layer_idx)
{
    int seq_len   = ctx->seq_len;
    int hidden    = BERT_HIDDEN_SIZE;
    int n_heads   = BERT_NUM_HEADS;
    int head_dim  = BERT_HEAD_DIM;
    float scale   = 1.0f / sqrtf((float)head_dim);  /* attention scale factor */

    /* Select weight offsets based on layer_idx */
    size_t qw_off, qb_off, kw_off, kb_off, vw_off, vb_off, ow_off, ob_off;
    float  q_scale, k_scale, v_scale, o_scale;

    if (layer_idx == 0) {
        qw_off = OFFSET_L0_ATTN_Q_W; qb_off = OFFSET_L0_ATTN_Q_B; q_scale = SCALE_L0_ATTN_Q;
        kw_off = OFFSET_L0_ATTN_K_W; kb_off = OFFSET_L0_ATTN_K_B; k_scale = SCALE_L0_ATTN_K;
        vw_off = OFFSET_L0_ATTN_V_W; vb_off = OFFSET_L0_ATTN_V_B; v_scale = SCALE_L0_ATTN_V;
        ow_off = OFFSET_L0_ATTN_O_W; ob_off = OFFSET_L0_ATTN_O_B; o_scale = SCALE_L0_ATTN_O;
    } else {
        qw_off = OFFSET_L1_ATTN_Q_W; qb_off = OFFSET_L1_ATTN_Q_B; q_scale = SCALE_L1_ATTN_Q;
        kw_off = OFFSET_L1_ATTN_K_W; kb_off = OFFSET_L1_ATTN_K_B; k_scale = SCALE_L1_ATTN_K;
        vw_off = OFFSET_L1_ATTN_V_W; vb_off = OFFSET_L1_ATTN_V_B; v_scale = SCALE_L1_ATTN_V;
        ow_off = OFFSET_L1_ATTN_O_W; ob_off = OFFSET_L1_ATTN_O_B; o_scale = SCALE_L1_ATTN_O;
    }

    /* ── Step 1: Project Q, K, V for all positions ─────────────────── */
    static float q_bias[BERT_HIDDEN_SIZE], k_bias[BERT_HIDDEN_SIZE], v_bias[BERT_HIDDEN_SIZE];
    int4_unpack_dequantize(flash_weights + qb_off, hidden, 1.0f, q_bias);
    int4_unpack_dequantize(flash_weights + kb_off, hidden, 1.0f, k_bias);
    int4_unpack_dequantize(flash_weights + vb_off, hidden, 1.0f, v_bias);

    for (int pos = 0; pos < seq_len; pos++) {
        int4_linear_forward(flash_weights + qw_off, q_bias, ctx->hidden[pos], ctx->attn_q[pos], hidden, hidden, q_scale);
        int4_linear_forward(flash_weights + kw_off, k_bias, ctx->hidden[pos], ctx->attn_k[pos], hidden, hidden, k_scale);
        int4_linear_forward(flash_weights + vw_off, v_bias, ctx->hidden[pos], ctx->attn_v[pos], hidden, hidden, v_scale);
    }

    /* ── Step 2: Per-head scaled dot-product attention ──────────────── */
    for (int h = 0; h < n_heads; h++) {
        int head_start = h * head_dim;

        /* Compute attention scores for this head */
        for (int qi = 0; qi < seq_len; qi++) {
            for (int ki = 0; ki < seq_len; ki++) {
                float dot = 0.0f;
                for (int d = 0; d < head_dim; d++) {
                    dot += ctx->attn_q[qi][head_start + d] * ctx->attn_k[ki][head_start + d];
                }
                ctx->attn_scores[h][qi][ki] = dot * scale;

                /* Apply attention mask (set -inf for padded positions) */
                if (ctx->attention_mask[ki] == 0) {
                    ctx->attn_scores[h][qi][ki] = -1e9f;
                }
            }
            /* Softmax over key dimension */
            bert_softmax(ctx->attn_scores[h][qi], seq_len);
        }

        /* Weighted sum of values */
        for (int qi = 0; qi < seq_len; qi++) {
            for (int d = 0; d < head_dim; d++) {
                float acc = 0.0f;
                for (int ki = 0; ki < seq_len; ki++) {
                    acc += ctx->attn_scores[h][qi][ki] * ctx->attn_v[ki][head_start + d];
                }
                ctx->attn_out[qi][head_start + d] = acc;
            }
        }
    }

    /* ── Step 3: Output projection ─────────────────────────────────── */
    static float o_bias[BERT_HIDDEN_SIZE];
    static float proj_out[BERT_HIDDEN_SIZE];
    int4_unpack_dequantize(flash_weights + ob_off, hidden, 1.0f, o_bias);

    for (int pos = 0; pos < seq_len; pos++) {
        int4_linear_forward(flash_weights + ow_off, o_bias, ctx->attn_out[pos], proj_out, hidden, hidden, o_scale);
        /* Residual connection */
        for (int h = 0; h < hidden; h++) {
            ctx->hidden[pos][h] = ctx->hidden[pos][h] + proj_out[h];
        }
    }
}

/* ─────────────────────────────────────────────────────────────────────
 * Feed-Forward Network (FFN)
 * FC1 (128→512) + GELU + FC2 (512→128)
 * ──────────────────────────────────────────────────────────────────── */
void bert_ffn(BertContext *ctx, const uint8_t *flash_weights, int layer_idx)
{
    int seq_len  = ctx->seq_len;
    int hidden   = BERT_HIDDEN_SIZE;
    int ffn_size = BERT_FFN_SIZE;

    size_t fc1w_off, fc1b_off, fc2w_off, fc2b_off;
    float  fc1_scale, fc2_scale;

    if (layer_idx == 0) {
        fc1w_off = OFFSET_L0_FFN1_W; fc1b_off = OFFSET_L0_FFN1_B; fc1_scale = SCALE_L0_FFN1;
        fc2w_off = OFFSET_L0_FFN2_W; fc2b_off = OFFSET_L0_FFN2_B; fc2_scale = SCALE_L0_FFN2;
    } else {
        fc1w_off = OFFSET_L1_FFN1_W; fc1b_off = OFFSET_L1_FFN1_B; fc1_scale = SCALE_L1_FFN1;
        fc2w_off = OFFSET_L1_FFN2_W; fc2b_off = OFFSET_L1_FFN2_B; fc2_scale = SCALE_L1_FFN2;
    }

    static float fc1_bias[BERT_FFN_SIZE];
    static float fc2_bias[BERT_HIDDEN_SIZE];
    static float ffn_out[BERT_HIDDEN_SIZE];

    int4_unpack_dequantize(flash_weights + fc1b_off, ffn_size, 1.0f, fc1_bias);
    int4_unpack_dequantize(flash_weights + fc2b_off, hidden,   1.0f, fc2_bias);

    for (int pos = 0; pos < seq_len; pos++) {
        /* FC1: hidden → ffn_intermediate */
        int4_linear_forward(flash_weights + fc1w_off, fc1_bias,
                            ctx->hidden[pos], ctx->ffn_inter[pos],
                            hidden, ffn_size, fc1_scale);

        /* GELU activation */
        for (int i = 0; i < ffn_size; i++) {
            ctx->ffn_inter[pos][i] = bert_gelu(ctx->ffn_inter[pos][i]);
        }

        /* FC2: ffn_intermediate → hidden */
        int4_linear_forward(flash_weights + fc2w_off, fc2_bias,
                            ctx->ffn_inter[pos], ffn_out,
                            ffn_size, hidden, fc2_scale);

        /* Residual connection */
        for (int h = 0; h < hidden; h++) {
            ctx->hidden[pos][h] = ctx->hidden[pos][h] + ffn_out[h];
        }
    }
}

/* ─────────────────────────────────────────────────────────────────────
 * Full Encoder Layer (attention + norm + FFN + norm)
 * ──────────────────────────────────────────────────────────────────── */
void bert_encoder_layer(BertContext *ctx, const uint8_t *flash_weights, int layer_idx)
{
    int seq_len = ctx->seq_len;
    int hidden  = BERT_HIDDEN_SIZE;

    size_t atn_norm_w_off, atn_norm_b_off, ffn_norm_w_off, ffn_norm_b_off;
    if (layer_idx == 0) {
        atn_norm_w_off = OFFSET_L0_ATN_NORM_W; atn_norm_b_off = OFFSET_L0_ATN_NORM_B;
        ffn_norm_w_off = OFFSET_L0_FFN_NORM_W; ffn_norm_b_off = OFFSET_L0_FFN_NORM_B;
    } else {
        atn_norm_w_off = OFFSET_L1_ATN_NORM_W; atn_norm_b_off = OFFSET_L1_ATN_NORM_B;
        ffn_norm_w_off = OFFSET_L1_FFN_NORM_W; ffn_norm_b_off = OFFSET_L1_FFN_NORM_B;
    }

    static float atn_norm_gamma[BERT_HIDDEN_SIZE], atn_norm_beta[BERT_HIDDEN_SIZE];
    static float ffn_norm_gamma[BERT_HIDDEN_SIZE], ffn_norm_beta[BERT_HIDDEN_SIZE];

    int4_unpack_dequantize(flash_weights + atn_norm_w_off, hidden, 1.0f, atn_norm_gamma);
    int4_unpack_dequantize(flash_weights + atn_norm_b_off, hidden, 1.0f, atn_norm_beta);
    int4_unpack_dequantize(flash_weights + ffn_norm_w_off, hidden, 1.0f, ffn_norm_gamma);
    int4_unpack_dequantize(flash_weights + ffn_norm_b_off, hidden, 1.0f, ffn_norm_beta);

    /* Self-Attention + residual already added inside bert_self_attention() */
    bert_self_attention(ctx, flash_weights, layer_idx);

    /* LayerNorm after attention */
    for (int pos = 0; pos < seq_len; pos++) {
        bert_layer_norm(ctx->hidden[pos], atn_norm_gamma, atn_norm_beta, hidden, 1e-12f);
    }

    /* FFN + residual already added inside bert_ffn() */
    bert_ffn(ctx, flash_weights, layer_idx);

    /* LayerNorm after FFN */
    for (int pos = 0; pos < seq_len; pos++) {
        bert_layer_norm(ctx->hidden[pos], ffn_norm_gamma, ffn_norm_beta, hidden, 1e-12f);
    }
}

/* ─────────────────────────────────────────────────────────────────────
 * Pooler: [CLS] token → dense(128→128) + Tanh
 * ──────────────────────────────────────────────────────────────────── */
void bert_pooler(BertContext *ctx, const uint8_t *flash_weights)
{
    int hidden = BERT_HIDDEN_SIZE;
    static float pooler_bias[BERT_HIDDEN_SIZE];
    int4_unpack_dequantize(flash_weights + OFFSET_POOLER_B, hidden, 1.0f, pooler_bias);

    /* Take [CLS] token (position 0) */
    int4_linear_forward(flash_weights + OFFSET_POOLER_W, pooler_bias,
                        ctx->hidden[0], ctx->cls_pooled,
                        hidden, hidden, SCALE_POOLER);

    /* Tanh activation */
    for (int i = 0; i < hidden; i++) {
        ctx->cls_pooled[i] = tanhf(ctx->cls_pooled[i]);
    }
}

/* ─────────────────────────────────────────────────────────────────────
 * Classifier Head: pooled(128) → logits(NUM_LABELS)
 * ──────────────────────────────────────────────────────────────────── */
void bert_classify(BertContext *ctx, const uint8_t *flash_weights)
{
    static float cls_bias[BERT_NUM_LABELS];
    int4_unpack_dequantize(flash_weights + OFFSET_CLASSIFIER_B, BERT_NUM_LABELS, 1.0f, cls_bias);

    int4_linear_forward(flash_weights + OFFSET_CLASSIFIER_W, cls_bias,
                        ctx->cls_pooled, ctx->logits,
                        BERT_HIDDEN_SIZE, BERT_NUM_LABELS, SCALE_CLASSIFIER);
}

/* ─────────────────────────────────────────────────────────────────────
 * Main Inference Entry Point
 * ──────────────────────────────────────────────────────────────────── */
int bert_infer(BertContext *ctx, const uint8_t *flash_weights)
{
    ESP_LOGI(TAG, "BERT inference start: seq_len=%d", ctx->seq_len);

    /* 1. Embedding lookup + embedding layer norm */
    bert_embedding_lookup(ctx, flash_weights);

    /* 2. Encoder layers */
    for (int layer = 0; layer < BERT_NUM_LAYERS; layer++) {
        ESP_LOGI(TAG, "  Encoder layer %d...", layer);
        bert_encoder_layer(ctx, flash_weights, layer);
    }

    /* 3. Pooler */
    bert_pooler(ctx, flash_weights);

    /* 4. Classifier */
    bert_classify(ctx, flash_weights);

    /* 5. Argmax */
    int pred_label = 0;
    float max_logit = ctx->logits[0];
    for (int i = 1; i < BERT_NUM_LABELS; i++) {
        if (ctx->logits[i] > max_logit) {
            max_logit  = ctx->logits[i];
            pred_label = i;
        }
    }

    ESP_LOGI(TAG, "BERT inference done: predicted class=%d (logit=%.3f)", pred_label, max_logit);
    return pred_label;
}
