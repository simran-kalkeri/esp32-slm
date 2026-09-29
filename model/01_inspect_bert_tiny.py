"""
01_inspect_bert_tiny.py
=======================
Run this LOCALLY (CPU is fine, no GPU needed).

Purpose:
  - Download prajjwal1/bert-tiny from HuggingFace
  - Print all tensor names, shapes, and sizes
  - Understand the parameter breakdown before quantization

Install requirements:
  pip install transformers torch

Run:
  python model/01_inspect_bert_tiny.py
"""

import torch
from transformers import BertModel, BertTokenizer, BertConfig

MODEL_ID = "prajjwal1/bert-tiny"

# ─────────────────────────────────────────────
# 1. Download model & tokenizer
# ─────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"Loading model: {MODEL_ID}")
print(f"{'='*60}\n")

tokenizer = BertTokenizer.from_pretrained(MODEL_ID)
model = BertModel.from_pretrained(MODEL_ID)
model.eval()

# ─────────────────────────────────────────────
# 2. Print config
# ─────────────────────────────────────────────
cfg = model.config
print("── Model Config ──────────────────────────────────────")
print(f"  hidden_size          : {cfg.hidden_size}")
print(f"  num_hidden_layers    : {cfg.num_hidden_layers}")
print(f"  num_attention_heads  : {cfg.num_attention_heads}")
print(f"  intermediate_size    : {cfg.intermediate_size}")
print(f"  vocab_size           : {cfg.vocab_size}")
print(f"  max_position_embeddings: {cfg.max_position_embeddings}")
print(f"  type_vocab_size      : {cfg.type_vocab_size}")
print()

# ─────────────────────────────────────────────
# 3. Print all tensors with shapes and sizes
# ─────────────────────────────────────────────
print("── All Parameter Tensors ─────────────────────────────")
total_params = 0
total_bytes_fp32 = 0
rows = []
for name, param in model.named_parameters():
    n_params = param.numel()
    total_params += n_params
    total_bytes_fp32 += n_params * 4
    rows.append((name, tuple(param.shape), n_params))

rows.sort(key=lambda x: -x[2])
for name, shape, n in rows:
    print(f"  {n:>10,}  {str(shape):<35}  {name}")

print()
print(f"── Summary ───────────────────────────────────────────")
print(f"  Total parameters     : {total_params:,}")
print(f"  FP32 model size      : {total_bytes_fp32 / 1024**2:.2f} MB")
print(f"  INT8 model size      : {total_bytes_fp32 / 1024**2 / 4:.2f} MB")
print(f"  INT4 model size      : {total_bytes_fp32 / 1024**2 / 8:.2f} MB")
print()

# ─────────────────────────────────────────────
# 4. Component breakdown
# ─────────────────────────────────────────────
def count_params(module):
    return sum(p.numel() for p in module.parameters())

print("── Parameter Breakdown ───────────────────────────────")
emb_params = count_params(model.embeddings)
enc_params  = count_params(model.encoder)
pool_params = count_params(model.pooler)
print(f"  Embeddings (vocab+pos+type+norm) : {emb_params:>10,}  ({emb_params/total_params*100:.1f}%)")
print(f"  Encoder (all layers)             : {enc_params:>10,}  ({enc_params/total_params*100:.1f}%)")
print(f"  Pooler                           : {pool_params:>10,}  ({pool_params/total_params*100:.1f}%)")
print()

for i, layer in enumerate(model.encoder.layer):
    n = count_params(layer)
    attn_n = count_params(layer.attention)
    ffn_n  = count_params(layer.intermediate) + count_params(layer.output)
    print(f"  Layer {i}: {n:>8,} total  (attn: {attn_n:,}  ffn: {ffn_n:,})")

# ─────────────────────────────────────────────
# 5. Quick FP32 inference sanity check
# ─────────────────────────────────────────────
print()
print("── Sanity Inference Test ─────────────────────────────")
test_input = "start cotton wash at 40 degrees"
inputs = tokenizer(test_input, return_tensors="pt", max_length=32, truncation=True, padding="max_length")
print(f"  Input: \"{test_input}\"")
print(f"  Tokens: {tokenizer.tokenize(test_input)}")
print(f"  Token IDs: {inputs['input_ids'][0].tolist()}")
print(f"  Sequence length used: {inputs['input_ids'].shape[1]}")

with torch.no_grad():
    outputs = model(**inputs)

cls_embedding = outputs.last_hidden_state[:, 0, :]
print(f"  CLS embedding shape: {cls_embedding.shape}")
print(f"  CLS embedding (first 8 values): {cls_embedding[0, :8].numpy().round(4)}")
print()
print("✓ Model loaded and FP32 inference works correctly.")
print()

# ─────────────────────────────────────────────
# 6. Vocabulary inspection
# ─────────────────────────────────────────────
print("── Tokenizer Vocab Sample ────────────────────────────")
print(f"  Total vocab size : {tokenizer.vocab_size}")
print(f"  [CLS] token id   : {tokenizer.cls_token_id}")
print(f"  [SEP] token id   : {tokenizer.sep_token_id}")
print(f"  [PAD] token id   : {tokenizer.pad_token_id}")
print(f"  [UNK] token id   : {tokenizer.unk_token_id}")
print()

washing_words = [
    "wash", "spin", "rinse", "temperature", "cotton",
    "delicate", "start", "stop", "pause", "degrees",
    "cycle", "quick", "warm", "cold", "hot"
]
print("  Token IDs for domain-specific washing machine words:")
for word in washing_words:
    tokens = tokenizer.tokenize(word)
    ids    = tokenizer.convert_tokens_to_ids(tokens)
    print(f"    '{word}' → {tokens} → {ids}")

print()
print("Next step: Run colab/bert_tiny_train_quant.py on Google Colab.")
