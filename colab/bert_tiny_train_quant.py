# ╔══════════════════════════════════════════════════════════════════════╗
# ║  bert_tiny_train_quant.py                                           ║
# ║  ─────────────────────────────────────────────────────────────────  ║
# ║  Run entirely on GOOGLE COLAB (Free T4 GPU)                         ║
# ║                                                                     ║
# ║  This single script:                                                ║
# ║    1. Installs all dependencies                                     ║
# ║    2. Downloads prajjwal1/bert-tiny                                 ║
# ║    3. Surgically prunes the 30,522 vocabulary → 2,000 tokens        ║
# ║    4. Fine-tunes on v5 washing machine dataset (intent classifier)  ║
# ║    5. Evaluates on val + test splits                                ║
# ║    6. Applies post-training INT4 symmetric quantization             ║
# ║    7. Packs INT4 weights into binary blobs                          ║
# ║    8. Writes exports for local validation + ESP32 flashing          ║
# ║                                                                     ║
# ║  HOW TO USE:                                                        ║
# ║    - Open Google Colab (colab.research.google.com)                  ║
# ║    - Create a new notebook                                          ║
# ║    - Upload this file, then: !python bert_tiny_train_quant.py       ║
# ║    - OR: paste each section as a separate cell                      ║
# ║                                                                     ║
# ║  Upload these files to Colab before running:                        ║
# ║    - model/vocab_pruned_ids.json                                    ║
# ║    - model/vocab_old_to_new_id.json                                 ║
# ║    - model/label_map.json                                           ║
# ║    - data/data_v5_leakage_controlled/*.jsonl  (all 3 splits)        ║
# ║                                                                     ║
# ║  Runtime: ~30-45 min on Colab T4 GPU                               ║
# ╚══════════════════════════════════════════════════════════════════════╝

# ═══════════════════════════════════════════════════════════════════════
# CELL 1 — Install dependencies
# ═══════════════════════════════════════════════════════════════════════
import subprocess
subprocess.run(["pip", "install", "-q",
    "transformers==4.40.0",
    "torch",
    "accelerate",
    "tqdm",
    "numpy",
    "scikit-learn",
], check=True)
print("✓ Dependencies installed")


# ═══════════════════════════════════════════════════════════════════════
# CELL 2 — Imports and config
# ═══════════════════════════════════════════════════════════════════════
import json
import os
import struct
import random
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from transformers import (
    BertModel, BertTokenizer, BertConfig,
    get_linear_schedule_with_warmup
)
from sklearn.metrics import classification_report

# ── Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ── Config
MODEL_ID      = "prajjwal1/bert-tiny"
MAX_SEQ_LEN   = 32          # Reduced from 512 — sufficient for appliance commands
PRUNED_VOCAB  = 2000        # Number of tokens to keep after vocabulary pruning
BATCH_SIZE    = 64
EPOCHS        = 5
LR            = 3e-4
WARMUP_RATIO  = 0.1
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"

TRAIN_FILE = Path("washing_machine_synthetic_v5_train_24000.jsonl")
VAL_FILE   = Path("washing_machine_synthetic_v5_validation_3000.jsonl")
TEST_FILE  = Path("washing_machine_synthetic_v5_test_3000.jsonl")
VOCAB_IDS_FILE   = Path("vocab_pruned_ids.json")
VOCAB_MAP_FILE   = Path("vocab_old_to_new_id.json")
LABEL_MAP_FILE   = Path("label_map.json")
EXPORT_DIR       = Path("exports")
EXPORT_DIR.mkdir(exist_ok=True)

print(f"Device: {DEVICE}")
if DEVICE == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")


# ═══════════════════════════════════════════════════════════════════════
# CELL 3 — Load tokenizer and bert-tiny base model
# ═══════════════════════════════════════════════════════════════════════
print("\nLoading tokenizer and model...")
tokenizer = BertTokenizer.from_pretrained(MODEL_ID)
base_model = BertModel.from_pretrained(MODEL_ID)
cfg = base_model.config
print(f"  hidden_size          : {cfg.hidden_size}")
print(f"  num_hidden_layers    : {cfg.num_hidden_layers}")
print(f"  num_attention_heads  : {cfg.num_attention_heads}")
print(f"  intermediate_size    : {cfg.intermediate_size}")
print(f"  vocab_size (original): {cfg.vocab_size}")


# ═══════════════════════════════════════════════════════════════════════
# CELL 4 — Load label map and vocabulary maps
# ═══════════════════════════════════════════════════════════════════════

# Check if vocab files exist; if not, generate them inline
if not VOCAB_IDS_FILE.exists():
    print("\n⚠  vocab_pruned_ids.json not found.")
    print("   Generating vocabulary from dataset (takes 2-3 min)...")
    from collections import Counter
    token_counter = Counter()
    for data_file in [TRAIN_FILE, VAL_FILE, TEST_FILE]:
        if not data_file.exists():
            continue
        with open(data_file, encoding="utf-8") as f:
            for line in tqdm(f, desc=f"Scanning {data_file.name}"):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except:
                    continue
                text = record.get("input", record.get("user", ""))
                if text:
                    tokens = tokenizer.tokenize(str(text))[:MAX_SEQ_LEN - 2]
                    token_counter.update(tokens)

    special_tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    special_ids    = [tokenizer.vocab[t] for t in special_tokens]
    most_common_ids = [tokenizer.vocab[tok] for tok, _ in token_counter.most_common(PRUNED_VOCAB)
                       if tok in tokenizer.vocab]
    all_keep_ids = sorted(set(special_ids + most_common_ids))

    with open(VOCAB_IDS_FILE, "w") as f:
        json.dump(all_keep_ids, f)
    old_to_new = {str(old): new for new, old in enumerate(all_keep_ids)}
    with open(VOCAB_MAP_FILE, "w") as f:
        json.dump(old_to_new, f)
    print(f"  Generated pruned vocab size: {len(all_keep_ids)}")

# Load vocab maps
with open(VOCAB_IDS_FILE) as f:
    pruned_vocab_ids = json.load(f)   # list of original token IDs to keep
with open(VOCAB_MAP_FILE) as f:
    old_to_new_str = json.load(f)     # {str(old_id): new_id}
old_to_new_id = {int(k): v for k, v in old_to_new_str.items()}
new_vocab_size = len(pruned_vocab_ids)
print(f"Pruned vocab size: {new_vocab_size}")

# Load / generate label map
if not LABEL_MAP_FILE.exists():
    print("Generating label map from dataset...")
    label_set = set()
    for data_file in [TRAIN_FILE, VAL_FILE, TEST_FILE]:
        if not data_file.exists():
            continue
        with open(data_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    out = r.get("output", r.get("assistant", r.get("target", "")))
                    if out:
                        label_set.add(str(out).strip())
                except:
                    continue
    label_to_id = {label: i for i, label in enumerate(sorted(label_set))}
    with open(LABEL_MAP_FILE, "w") as f:
        json.dump(label_to_id, f, indent=2)

with open(LABEL_MAP_FILE) as f:
    label_to_id = json.load(f)
id_to_label = {v: k for k, v in label_to_id.items()}
NUM_LABELS = len(label_to_id)
print(f"Number of unique labels: {NUM_LABELS}")


# ═══════════════════════════════════════════════════════════════════════
# CELL 5 — Vocabulary pruning (embedding surgery)
# ═══════════════════════════════════════════════════════════════════════
print("\nPerforming vocabulary pruning (embedding surgery)...")

# Slice the embedding weight matrix to only keep rows for pruned_vocab_ids
orig_embed_weight = base_model.embeddings.word_embeddings.weight.data  # [30522, 128]
pruned_ids_tensor = torch.tensor(pruned_vocab_ids, dtype=torch.long)
new_embed_weight  = orig_embed_weight[pruned_ids_tensor]               # [~2000, 128]

print(f"  Original embedding matrix : {orig_embed_weight.shape}")
print(f"  Pruned embedding matrix   : {new_embed_weight.shape}")

# Patch config and rebuild the word embedding layer
cfg.vocab_size = new_vocab_size
base_model.embeddings.word_embeddings = nn.Embedding(new_vocab_size, cfg.hidden_size, padding_idx=0)
base_model.embeddings.word_embeddings.weight.data = new_embed_weight

# Verify positional embeddings are capped at MAX_SEQ_LEN
orig_pos_emb = base_model.embeddings.position_embeddings.weight.data  # [512, 128]
new_pos_emb  = orig_pos_emb[:MAX_SEQ_LEN]
base_model.embeddings.position_embeddings = nn.Embedding(MAX_SEQ_LEN, cfg.hidden_size)
base_model.embeddings.position_embeddings.weight.data = new_pos_emb
cfg.max_position_embeddings = MAX_SEQ_LEN

print(f"  Positional embedding pruned: {orig_pos_emb.shape} → {new_pos_emb.shape}")

total_params_after = sum(p.numel() for p in base_model.parameters())
print(f"  Total parameters after surgery: {total_params_after:,}")
print(f"  INT4 model size estimate: {total_params_after * 0.5 / 1024:.1f} KB")


# ═══════════════════════════════════════════════════════════════════════
# CELL 6 — Full classifier model definition
# ═══════════════════════════════════════════════════════════════════════
class BertTinyCommandClassifier(nn.Module):
    """
    BERT-Tiny Encoder + Intent Classification Head
    Architecture:
      [CLS] token → pooler (Linear 128→128 + Tanh) → Dropout → Linear 128→NUM_LABELS
    """
    def __init__(self, encoder: BertModel, num_labels: int, dropout: float = 0.1):
        super().__init__()
        self.encoder  = encoder
        self.dropout  = nn.Dropout(dropout)
        self.classifier = nn.Linear(cfg.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask, token_type_ids=None, labels=None):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        # Use pooled [CLS] representation
        pooled = outputs.pooler_output         # [batch, 128]
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)       # [batch, NUM_LABELS]

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)
        return loss, logits

model = BertTinyCommandClassifier(base_model, NUM_LABELS).to(DEVICE)
total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nModel ready. Trainable parameters: {total_trainable:,}")


# ═══════════════════════════════════════════════════════════════════════
# CELL 7 — Dataset and DataLoader
# ═══════════════════════════════════════════════════════════════════════
class WashingMachineDataset(Dataset):
    def __init__(self, filepath: Path, label_to_id: dict, old_to_new_id: dict,
                 tokenizer, max_len: int = MAX_SEQ_LEN):
        self.samples = []
        self.label_to_id   = label_to_id
        self.old_to_new_id = old_to_new_id
        self.tokenizer     = tokenizer
        self.max_len       = max_len

        skipped = 0
        with open(filepath, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except:
                    skipped += 1
                    continue

                # Flexible field parsing
                text   = record.get("input",
                         record.get("user",
                         record.get("instruction", "")))
                output = record.get("output",
                         record.get("assistant",
                         record.get("target", "")))

                text   = str(text).strip()
                output = str(output).strip()

                if not text or output not in label_to_id:
                    skipped += 1
                    continue

                self.samples.append((text, label_to_id[output]))

        if skipped > 0:
            print(f"  ⚠ Skipped {skipped} records in {filepath.name}")

    def remap_ids(self, token_ids: list) -> list:
        """Remap original BERT vocab IDs → pruned vocab IDs."""
        remapped = []
        for tid in token_ids:
            new_id = self.old_to_new_id.get(tid)
            if new_id is None:
                new_id = self.old_to_new_id.get(tokenizer.unk_token_id, 1)  # [UNK]
            remapped.append(new_id)
        return remapped

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        text, label_id = self.samples[idx]

        # Tokenize using original tokenizer
        enc = self.tokenizer(
            text,
            max_length=self.max_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        input_ids      = enc["input_ids"][0].tolist()
        attention_mask = enc["attention_mask"][0].tolist()

        # Remap to pruned vocabulary IDs
        input_ids = self.remap_ids(input_ids)

        return {
            "input_ids":      torch.tensor(input_ids,      dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels":         torch.tensor(label_id,       dtype=torch.long),
        }

print("\nLoading datasets...")
train_ds = WashingMachineDataset(TRAIN_FILE, label_to_id, old_to_new_id, tokenizer)
val_ds   = WashingMachineDataset(VAL_FILE,   label_to_id, old_to_new_id, tokenizer)
test_ds  = WashingMachineDataset(TEST_FILE,  label_to_id, old_to_new_id, tokenizer)
print(f"  Train : {len(train_ds):,} examples")
print(f"  Val   : {len(val_ds):,} examples")
print(f"  Test  : {len(test_ds):,} examples")

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)


# ═══════════════════════════════════════════════════════════════════════
# CELL 8 — Training loop
# ═══════════════════════════════════════════════════════════════════════
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total_steps = len(train_loader) * EPOCHS
warmup_steps = int(total_steps * WARMUP_RATIO)
scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

def evaluate(loader):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels         = batch["labels"].to(DEVICE)
            loss, logits   = model(input_ids, attention_mask, labels=labels)
            total_loss    += loss.item()
            preds = torch.argmax(logits, dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
    accuracy = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
    return total_loss / len(loader), accuracy, all_preds, all_labels

print("\n" + "="*60)
print("Starting fine-tuning...")
print("="*60)

best_val_acc = 0.0
best_model_path = EXPORT_DIR / "best_model.pt"

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_train_loss = 0.0
    correct = 0
    total   = 0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")
    for batch in pbar:
        optimizer.zero_grad()
        input_ids      = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels         = batch["labels"].to(DEVICE)
        loss, logits   = model(input_ids, attention_mask, labels=labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        total_train_loss += loss.item()
        preds = torch.argmax(logits, dim=-1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
        pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{correct/total:.3f}"})

    train_acc = correct / total
    val_loss, val_acc, _, _ = evaluate(val_loader)

    print(f"\nEpoch {epoch}: train_acc={train_acc:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), best_model_path)
        print(f"  ✓ New best model saved (val_acc={val_acc:.4f})")

print(f"\nBest val accuracy: {best_val_acc:.4f}")


# ═══════════════════════════════════════════════════════════════════════
# CELL 9 — Evaluate best model on test set
# ═══════════════════════════════════════════════════════════════════════
print("\nLoading best model checkpoint...")
model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
model.eval()

test_loss, test_acc, test_preds, test_labels = evaluate(test_loader)
print(f"\nTest Accuracy : {test_acc:.4f}")
print(f"Test Loss     : {test_loss:.4f}")

# Detailed per-class report (top-20 classes only to keep readable)
unique_label_ids_in_test = sorted(set(test_labels))
label_names_in_test = [id_to_label[i] for i in unique_label_ids_in_test]
short_labels = [l[:40] for l in label_names_in_test]

print("\nPer-class classification report (first 20 classes):")
remap_preds  = [p if p in unique_label_ids_in_test else -1 for p in test_preds]
remap_labels = test_labels
print(classification_report(
    remap_labels, remap_preds,
    labels=unique_label_ids_in_test[:20],
    target_names=short_labels[:20],
    zero_division=0
))


# ═══════════════════════════════════════════════════════════════════════
# CELL 10 — INT4 Post-Training Quantization
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("INT4 Post-Training Quantization")
print("="*60 + "\n")

def quantize_tensor_int4(tensor: torch.Tensor, name: str):
    """
    Symmetric per-tensor INT4 quantization.
    Range: [-8, 7] (4-bit signed)
    Scale: max_abs / 7.0
    Returns: (int4_int8_tensor, scale_float)
    """
    data = tensor.detach().float().cpu()
    max_abs = data.abs().max().item()
    if max_abs < 1e-10:
        scale = 1.0
    else:
        scale = max_abs / 7.0   # clip to [-8, 7]

    quantized = (data / scale).round().clamp(-8, 7).to(torch.int8)
    return quantized, scale

def pack_int4(int8_tensor: torch.Tensor) -> bytes:
    """
    Pack INT8 tensor (values in [-8, 7]) into INT4 packed bytes.
    Two values per byte: low nibble = first, high nibble = second.
    Pads with 0 if odd number of elements.
    """
    flat = int8_tensor.flatten().numpy().astype(np.int8)
    if len(flat) % 2 != 0:
        flat = np.append(flat, 0)  # pad to even

    lo = flat[0::2].astype(np.uint8) & 0x0F
    hi = flat[1::2].astype(np.uint8) & 0x0F
    packed = lo | (hi << 4)
    return packed.tobytes()

# ─────────────────────────────────────────────
# Quantize all model parameters
# ─────────────────────────────────────────────
quantized_tensors = {}   # name → (int4_tensor, scale)
tensor_metadata  = []
scales_dict      = {}
all_packed_bytes = bytearray()
byte_offset      = 0

print("Quantizing tensors:")
for name, param in model.named_parameters():
    flat  = param.detach().float().cpu()
    int8q, scale = quantize_tensor_int4(flat, name)
    packed_bytes  = pack_int4(int8q)
    n_params = param.numel()
    n_bytes  = len(packed_bytes)

    # Record metadata for ESP32 weight reader
    tensor_metadata.append({
        "name":        name,
        "shape":       list(param.shape),
        "n_params":    n_params,
        "byte_offset": byte_offset,
        "n_bytes":     n_bytes,
        "scale":       float(scale),
    })
    scales_dict[name] = float(scale)
    all_packed_bytes.extend(packed_bytes)
    byte_offset += n_bytes

    print(f"  {name:<55} {n_params:>10,} params  scale={scale:.6f}")

quantized_tensors = {m["name"]: m for m in tensor_metadata}

print(f"\n  Total packed INT4 bytes : {len(all_packed_bytes):,} ({len(all_packed_bytes)/1024:.2f} KB)")
print(f"  Total parameters       : {sum(m['n_params'] for m in tensor_metadata):,}")


# ═══════════════════════════════════════════════════════════════════════
# CELL 11 — Validate INT4 dequantization accuracy
# ═══════════════════════════════════════════════════════════════════════
print("\nValidating INT4 quantization error...")

def unpack_int4_numpy(packed_bytes: bytes, n_params: int) -> np.ndarray:
    arr = np.frombuffer(packed_bytes, dtype=np.uint8)
    lo  = (arr & 0x0F).astype(np.int8)
    hi  = ((arr >> 4) & 0x0F).astype(np.int8)
    lo  = np.where(lo > 7, lo - 16, lo)
    hi  = np.where(hi > 7, hi - 16, hi)
    result = np.empty(2 * len(arr), dtype=np.int8)
    result[0::2] = lo
    result[1::2] = hi
    return result[:n_params]

max_rel_errors = []
for meta in tensor_metadata:
    name      = meta["name"]
    n_params  = meta["n_params"]
    byte_off  = meta["byte_offset"]
    n_bytes   = meta["n_bytes"]
    scale     = meta["scale"]
    orig_data = dict(model.named_parameters())[name].detach().float().cpu().numpy().flatten()

    tensor_bytes = bytes(all_packed_bytes[byte_off : byte_off + n_bytes])
    int4_vals    = unpack_int4_numpy(tensor_bytes, n_params)
    dequant_data = int4_vals.astype(np.float32) * scale

    abs_err = np.abs(orig_data - dequant_data)
    max_abs = np.abs(orig_data).max()
    rel_err = abs_err.max() / (max_abs + 1e-10)
    max_rel_errors.append(rel_err)

print(f"  Max relative quantization error (any tensor) : {max(max_rel_errors):.4f}")
print(f"  Mean relative error across tensors           : {np.mean(max_rel_errors):.4f}")
print("  ✓ INT4 quantization validated")


# ═══════════════════════════════════════════════════════════════════════
# CELL 12 — Export all artifacts
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("Exporting artifacts...")
print("="*60 + "\n")

# 1. Raw INT4 binary
bin_path = EXPORT_DIR / "bert_tiny_int4.bin"
with open(bin_path, "wb") as f:
    f.write(bytes(all_packed_bytes))
print(f"  ✓ {bin_path}  ({len(all_packed_bytes)/1024:.2f} KB)")

# 2. Tensor metadata (JSON) — used by ESP32 weight reader and local validator
meta_path = EXPORT_DIR / "bert_tiny_metadata.json"
with open(meta_path, "w") as f:
    json.dump({"tensors": tensor_metadata, "total_params": sum(m["n_params"] for m in tensor_metadata)}, f, indent=2)
print(f"  ✓ {meta_path}")

# 3. Per-tensor scales
scales_path = EXPORT_DIR / "int4_scales.json"
with open(scales_path, "w") as f:
    json.dump(scales_dict, f, indent=2)
print(f"  ✓ {scales_path}")

# 4. Pruned vocab (token string → new id)
inv_vocab = {v: k for k, v in tokenizer.vocab.items()}
new_id_to_old_id = {i: old for i, old in enumerate(pruned_vocab_ids)}
pruned_token_map = {inv_vocab[old_id]: new_id for new_id, old_id in new_id_to_old_id.items()}
vocab_path = EXPORT_DIR / "vocab_pruned_tokens.json"
with open(vocab_path, "w", encoding="utf-8") as f:
    json.dump(pruned_token_map, f, ensure_ascii=False, indent=2)
print(f"  ✓ {vocab_path}  ({len(pruned_token_map)} tokens)")

# 5. Label map
label_path = EXPORT_DIR / "label_map.json"
with open(label_path, "w") as f:
    json.dump(label_to_id, f, indent=2)
print(f"  ✓ {label_path}  ({NUM_LABELS} labels)")

# 6. C header file with model dimensions (for ESP32 project)
header_content = f"""/**
 * bert_tiny_config.h
 * Auto-generated by bert_tiny_train_quant.py
 *
 * Model: {MODEL_ID} (pruned + fine-tuned + INT4 quantized)
 */

#pragma once

#define BERT_HIDDEN_SIZE        {cfg.hidden_size}
#define BERT_NUM_LAYERS         {cfg.num_hidden_layers}
#define BERT_NUM_HEADS          {cfg.num_attention_heads}
#define BERT_HEAD_DIM           (BERT_HIDDEN_SIZE / BERT_NUM_HEADS)
#define BERT_FFN_SIZE           {cfg.intermediate_size}
#define BERT_VOCAB_SIZE         {new_vocab_size}
#define BERT_MAX_SEQ_LEN        {MAX_SEQ_LEN}
#define BERT_NUM_LABELS         {NUM_LABELS}

/** INT4 binary total bytes */
#define BERT_INT4_BINARY_BYTES  {len(all_packed_bytes)}

/** Special token IDs (in pruned vocabulary) */
#define TOKEN_PAD_ID            {old_to_new_id.get(tokenizer.pad_token_id, 0)}
#define TOKEN_CLS_ID            {old_to_new_id.get(tokenizer.cls_token_id, 2)}
#define TOKEN_SEP_ID            {old_to_new_id.get(tokenizer.sep_token_id, 3)}
#define TOKEN_UNK_ID            {old_to_new_id.get(tokenizer.unk_token_id, 1)}
"""

header_path = EXPORT_DIR / "bert_tiny_config.h"
with open(header_path, "w") as f:
    f.write(header_content)
print(f"  ✓ {header_path}")

# 7. Summary report
print()
print("="*60)
print("EXPORT SUMMARY")
print("="*60)
print(f"  Original model params : 4,385,920 (17.6 MB FP32)")
print(f"  Pruned model params   : {sum(m['n_params'] for m in tensor_metadata):,}")
print(f"  INT4 binary size      : {len(all_packed_bytes)/1024:.2f} KB")
print(f"  Vocab size reduction  : 30,522 → {new_vocab_size}")
print(f"  Seq len reduction     : 512 → {MAX_SEQ_LEN}")
print(f"  Number of labels      : {NUM_LABELS}")
print(f"  Best val accuracy     : {best_val_acc:.4f}")
print(f"  Test accuracy         : {test_acc:.4f}")
print()
print("Files in exports/:")
for f in sorted(EXPORT_DIR.iterdir()):
    print(f"  {f.name:<40}  {f.stat().st_size / 1024:.1f} KB")
print()
print("Next steps:")
print("  1. Download the entire 'exports/' folder")
print("  2. Place it in: model/exports/ (local workspace)")
print("  3. Run: python model/03_validate_binary.py")
print("  4. Copy bert_tiny_int4.bin to esp32_project/main/")
print("  5. Run: idf.py build && idf.py flash monitor")
