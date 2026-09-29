"""
04_generate_c_offsets.py
========================
Run this LOCALLY after downloading the Colab exports.

Purpose:
  - Reads model/exports/bert_tiny_metadata.json
  - Patches bert_inference.c with the exact byte offsets and scale values
    for every tensor in the INT4 binary
  - You no longer need to manually edit OFFSET_* defines in bert_inference.c

Run:
  python model/04_generate_c_offsets.py

Output:
  Directly patches esp32_project/main/bert_inference.c in-place.
"""

import json
import re
from pathlib import Path

METADATA_FILE   = Path("model/exports/bert_tiny_metadata.json")
INFERENCE_C     = Path("esp32_project/main/bert_inference.c")

if not METADATA_FILE.exists():
    print(f"ERROR: {METADATA_FILE} not found. Download Colab exports first.")
    exit(1)

with open(METADATA_FILE) as f:
    metadata = json.load(f)

# Build name → {byte_offset, scale} map
tensor_map = {t["name"]: t for t in metadata["tensors"]}

# Mapping: C define name → HuggingFace tensor name pattern
# The HuggingFace BertModel names the sub-model encoder as just "encoder"
# The classifier is named "classifier.weight" etc.
OFFSET_MAP = {
    # Embeddings
    "OFFSET_EMBED_WORD":    "encoder.embeddings.word_embeddings.weight",
    "SCALE_EMBED_WORD":     "encoder.embeddings.word_embeddings.weight",
    "OFFSET_EMBED_POS":     "encoder.embeddings.position_embeddings.weight",
    "SCALE_EMBED_POS":      "encoder.embeddings.position_embeddings.weight",
    "OFFSET_EMBED_NORM_W":  "encoder.embeddings.LayerNorm.weight",
    "OFFSET_EMBED_NORM_B":  "encoder.embeddings.LayerNorm.bias",

    # Layer 0 Attention
    "OFFSET_L0_ATTN_Q_W":  "encoder.encoder.layer.0.attention.self.query.weight",
    "SCALE_L0_ATTN_Q":     "encoder.encoder.layer.0.attention.self.query.weight",
    "OFFSET_L0_ATTN_Q_B":  "encoder.encoder.layer.0.attention.self.query.bias",
    "OFFSET_L0_ATTN_K_W":  "encoder.encoder.layer.0.attention.self.key.weight",
    "SCALE_L0_ATTN_K":     "encoder.encoder.layer.0.attention.self.key.weight",
    "OFFSET_L0_ATTN_K_B":  "encoder.encoder.layer.0.attention.self.key.bias",
    "OFFSET_L0_ATTN_V_W":  "encoder.encoder.layer.0.attention.self.value.weight",
    "SCALE_L0_ATTN_V":     "encoder.encoder.layer.0.attention.self.value.weight",
    "OFFSET_L0_ATTN_V_B":  "encoder.encoder.layer.0.attention.self.value.bias",
    "OFFSET_L0_ATTN_O_W":  "encoder.encoder.layer.0.attention.output.dense.weight",
    "SCALE_L0_ATTN_O":     "encoder.encoder.layer.0.attention.output.dense.weight",
    "OFFSET_L0_ATTN_O_B":  "encoder.encoder.layer.0.attention.output.dense.bias",
    "OFFSET_L0_ATN_NORM_W":"encoder.encoder.layer.0.attention.output.LayerNorm.weight",
    "OFFSET_L0_ATN_NORM_B":"encoder.encoder.layer.0.attention.output.LayerNorm.bias",

    # Layer 0 FFN
    "OFFSET_L0_FFN1_W":    "encoder.encoder.layer.0.intermediate.dense.weight",
    "SCALE_L0_FFN1":       "encoder.encoder.layer.0.intermediate.dense.weight",
    "OFFSET_L0_FFN1_B":    "encoder.encoder.layer.0.intermediate.dense.bias",
    "OFFSET_L0_FFN2_W":    "encoder.encoder.layer.0.output.dense.weight",
    "SCALE_L0_FFN2":       "encoder.encoder.layer.0.output.dense.weight",
    "OFFSET_L0_FFN2_B":    "encoder.encoder.layer.0.output.dense.bias",
    "OFFSET_L0_FFN_NORM_W":"encoder.encoder.layer.0.output.LayerNorm.weight",
    "OFFSET_L0_FFN_NORM_B":"encoder.encoder.layer.0.output.LayerNorm.bias",

    # Layer 1 Attention
    "OFFSET_L1_ATTN_Q_W":  "encoder.encoder.layer.1.attention.self.query.weight",
    "SCALE_L1_ATTN_Q":     "encoder.encoder.layer.1.attention.self.query.weight",
    "OFFSET_L1_ATTN_Q_B":  "encoder.encoder.layer.1.attention.self.query.bias",
    "OFFSET_L1_ATTN_K_W":  "encoder.encoder.layer.1.attention.self.key.weight",
    "SCALE_L1_ATTN_K":     "encoder.encoder.layer.1.attention.self.key.weight",
    "OFFSET_L1_ATTN_K_B":  "encoder.encoder.layer.1.attention.self.key.bias",
    "OFFSET_L1_ATTN_V_W":  "encoder.encoder.layer.1.attention.self.value.weight",
    "SCALE_L1_ATTN_V":     "encoder.encoder.layer.1.attention.self.value.weight",
    "OFFSET_L1_ATTN_V_B":  "encoder.encoder.layer.1.attention.self.value.bias",
    "OFFSET_L1_ATTN_O_W":  "encoder.encoder.layer.1.attention.output.dense.weight",
    "SCALE_L1_ATTN_O":     "encoder.encoder.layer.1.attention.output.dense.weight",
    "OFFSET_L1_ATTN_O_B":  "encoder.encoder.layer.1.attention.output.dense.bias",
    "OFFSET_L1_ATN_NORM_W":"encoder.encoder.layer.1.attention.output.LayerNorm.weight",
    "OFFSET_L1_ATN_NORM_B":"encoder.encoder.layer.1.attention.output.LayerNorm.bias",

    # Layer 1 FFN
    "OFFSET_L1_FFN1_W":    "encoder.encoder.layer.1.intermediate.dense.weight",
    "SCALE_L1_FFN1":       "encoder.encoder.layer.1.intermediate.dense.weight",
    "OFFSET_L1_FFN1_B":    "encoder.encoder.layer.1.intermediate.dense.bias",
    "OFFSET_L1_FFN2_W":    "encoder.encoder.layer.1.output.dense.weight",
    "SCALE_L1_FFN2":       "encoder.encoder.layer.1.output.dense.weight",
    "OFFSET_L1_FFN2_B":    "encoder.encoder.layer.1.output.dense.bias",
    "OFFSET_L1_FFN_NORM_W":"encoder.encoder.layer.1.output.LayerNorm.weight",
    "OFFSET_L1_FFN_NORM_B":"encoder.encoder.layer.1.output.LayerNorm.bias",

    # Pooler
    "OFFSET_POOLER_W":     "encoder.pooler.dense.weight",
    "SCALE_POOLER":        "encoder.pooler.dense.weight",
    "OFFSET_POOLER_B":     "encoder.pooler.dense.bias",

    # Classifier
    "OFFSET_CLASSIFIER_W": "classifier.weight",
    "SCALE_CLASSIFIER":    "classifier.weight",
    "OFFSET_CLASSIFIER_B": "classifier.bias",
}

def get_value(define_name, tensor_map):
    tensor_name = OFFSET_MAP.get(define_name)
    if tensor_name is None:
        return None
    t = tensor_map.get(tensor_name)
    if t is None:
        # Try without the "encoder." prefix (some naming conventions differ)
        alt_name = tensor_name.replace("encoder.encoder", "bert.encoder")
        t = tensor_map.get(alt_name)
    if t is None:
        print(f"  WARNING: tensor not found for {define_name}: {tensor_name}")
        return None

    if define_name.startswith("SCALE_"):
        return f"{t['scale']:.8f}f"
    else:  # OFFSET_
        return str(t["byte_offset"])

# Read the C file
with open(INFERENCE_C, "r") as f:
    content = f.read()

# Patch each define
patches_applied = 0
for define_name in OFFSET_MAP:
    value = get_value(define_name, tensor_map)
    if value is None:
        continue

    # Match: #define DEFINE_NAME <old_value>
    pattern = rf'(#define\s+{re.escape(define_name)}\s+)\S+'
    new_line = rf'\g<1>{value}'
    new_content, n = re.subn(pattern, new_line, content)

    if n > 0:
        content = new_content
        patches_applied += 1
        print(f"  ✓ {define_name:<30} = {value}")
    else:
        print(f"  ⚠ Pattern not found: {define_name}")

# Write back
with open(INFERENCE_C, "w") as f:
    f.write(content)

print()
print(f"Patches applied: {patches_applied}/{len(OFFSET_MAP)}")
print(f"Updated: {INFERENCE_C}")
print()
print("Next step: idf.py build && idf.py flash monitor")
