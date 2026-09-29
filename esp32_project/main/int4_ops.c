/**
 * int4_ops.c
 * ==========
 * ESP32 INT4 weight unpacking and linear layer implementation.
 */

#include "int4_ops.h"
#include <string.h>
#include <math.h>
#include "esp_log.h"

static const char *TAG = "INT4_OPS";

/* ─────────────────────────────────────────────────────────────────────
 * int4_unpack_dequantize
 * Full unpack of n_weights INT4 values → float32 array in SRAM.
 * Use this for small tensors (embeddings lookup, bias, layer norm params).
 * ──────────────────────────────────────────────────────────────────── */
void int4_unpack_dequantize(
    const uint8_t *flash_src,
    size_t         n_weights,
    float          scale,
    float         *out_fp32
)
{
    size_t n_bytes = (n_weights + 1) / 2;   /* ceil(n_weights / 2) */

    for (size_t byte_idx = 0; byte_idx < n_bytes; byte_idx++) {
        uint8_t packed = flash_src[byte_idx];

        /* Unpack low nibble (first weight) */
        int8_t w0 = (int8_t)(packed & 0x0F);
        if (w0 > 7) w0 -= 16;              /* sign-extend 4-bit → 8-bit */

        size_t idx0 = byte_idx * 2;
        if (idx0 < n_weights) {
            out_fp32[idx0] = (float)w0 * scale;
        }

        /* Unpack high nibble (second weight) */
        int8_t w1 = (int8_t)((packed >> 4) & 0x0F);
        if (w1 > 7) w1 -= 16;

        size_t idx1 = byte_idx * 2 + 1;
        if (idx1 < n_weights) {
            out_fp32[idx1] = (float)w1 * scale;
        }
    }
}

/* ─────────────────────────────────────────────────────────────────────
 * int4_linear_forward
 * Row-wise matvec: out[i] = bias[i] + sum_j( w[i,j] * in[j] )
 *
 * Strategy: process one output row at a time to keep SRAM usage tiny.
 * For a row of in_features weights:
 *   SRAM used = 0 (weights stay in registers, in_vec stays in SRAM)
 * ──────────────────────────────────────────────────────────────────── */
void int4_linear_forward(
    const uint8_t *flash_weights,
    const float   *flash_bias,
    const float   *in_vec,
    float         *out_vec,
    int            in_features,
    int            out_features,
    float          scale
)
{
    /* Each row has in_features weights → ceil(in_features / 2) packed bytes */
    int row_bytes = (in_features + 1) / 2;

    for (int row = 0; row < out_features; row++) {
        const uint8_t *row_ptr = flash_weights + row * row_bytes;
        float acc = (flash_bias != NULL) ? flash_bias[row] : 0.0f;

        int col = 0;
        /* Process pairs of weights (2 per byte) */
        for (int byte_idx = 0; byte_idx < row_bytes; byte_idx++) {
            uint8_t packed = row_ptr[byte_idx];

            /* Low nibble → weight at col */
            int8_t w0 = (int8_t)(packed & 0x0F);
            if (w0 > 7) w0 -= 16;
            if (col < in_features) {
                acc += (float)w0 * scale * in_vec[col];
                col++;
            }

            /* High nibble → weight at col+1 */
            int8_t w1 = (int8_t)((packed >> 4) & 0x0F);
            if (w1 > 7) w1 -= 16;
            if (col < in_features) {
                acc += (float)w1 * scale * in_vec[col];
                col++;
            }
        }
        out_vec[row] = acc;
    }
}
