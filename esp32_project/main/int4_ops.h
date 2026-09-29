/**
 * int4_ops.h
 * ==========
 * INT4 unpacking and dequantization operations for ESP32.
 *
 * The INT4 binary stores two 4-bit signed weights per byte:
 *   low  nibble (bits 3:0) = first weight  w0
 *   high nibble (bits 7:4) = second weight w1
 *   Values are signed: range [-8, 7]
 *
 * All weights are stored in Flash (read-only).
 * A small working buffer in SRAM is used for the currently active tensor.
 */

#pragma once

#include <stdint.h>
#include <stddef.h>

/** Working buffer size in SRAM for unpacked weights.
 *  Set to 32 KB to handle the largest single tensor (FFN intermediate).
 *  Peak usage: 32 * 512 * 4 bytes = 65,536 bytes for FFN activation.
 *  For weight unpacking alone, 32 KB is sufficient for all layers.
 */
#define INT4_WORKING_BUFFER_BYTES (32 * 1024)

/**
 * Unpack a block of INT4 weights from Flash into a float32 working buffer.
 *
 * @param flash_src    Pointer to packed INT4 bytes in Flash (read-only)
 * @param n_weights    Number of weight values to unpack
 * @param scale        Per-tensor quantization scale (max_abs / 7.0)
 * @param out_fp32     Output buffer in SRAM (caller must allocate n_weights * 4 bytes)
 *
 * Memory contract:
 *   - flash_src points into Flash (mmap'd or EMBED_FILE) — do not write
 *   - out_fp32 is in SRAM — must be pre-allocated by caller
 */
void int4_unpack_dequantize(
    const uint8_t *flash_src,
    size_t         n_weights,
    float          scale,
    float         *out_fp32
);

/**
 * Matvec multiply with on-the-fly INT4 dequantization.
 *
 * Computes: out[i] = bias[i] + scale * sum_j( int4_weight[i*in_features + j] * in_vec[j] )
 *
 * Weights are read directly from Flash, dequantized one row at a time.
 * This avoids unpacking the entire weight matrix into SRAM at once.
 *
 * @param flash_weights  Packed INT4 weight matrix [out_features * in_features], in Flash
 * @param bias           Bias vector [out_features], in Flash (FP32)
 * @param in_vec         Input vector [in_features], in SRAM
 * @param out_vec        Output vector [out_features], in SRAM
 * @param in_features    Number of input features
 * @param out_features   Number of output features
 * @param scale          Per-tensor weight scale
 */
void int4_linear_forward(
    const uint8_t *flash_weights,
    const float   *flash_bias,
    const float   *in_vec,
    float         *out_vec,
    int            in_features,
    int            out_features,
    float          scale
);
