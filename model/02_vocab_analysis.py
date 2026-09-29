"""
02_vocab_analysis.py
====================
Run this LOCALLY before uploading to Colab.

Purpose:
  - Scan the v5 dataset (train + val + test) to find every unique token
    that BERT-Tiny's WordPiece tokenizer produces for every example input
  - Build a pruned vocabulary list of the top-N most frequent tokens
    plus mandatory special tokens ([CLS], [SEP], [PAD], [UNK])
  - Save:
      vocab_pruned_ids.json      → token_id list to keep (for model surgery on Colab)
      vocab_pruned_tokens.json   → human-readable token → id map
      vocab_report.txt           → analysis report

Install requirements:
  pip install transformers tqdm

Run:
  python model/02_vocab_analysis.py
"""

import json
import re
from collections import Counter
from pathlib import Path
from tqdm import tqdm
from transformers import BertTokenizer

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
MODEL_ID    = "prajjwal1/bert-tiny"
MAX_SEQ_LEN = 32
TOP_N_TOKENS = 2000          # How many tokens to keep in pruned vocabulary

DATA_ROOT = Path("data/data_v5_leakage_controlled")
DATA_FILES = [
    DATA_ROOT / "washing_machine_synthetic_v5_train_24000.jsonl",
    DATA_ROOT / "washing_machine_synthetic_v5_validation_3000.jsonl",
    DATA_ROOT / "washing_machine_synthetic_v5_test_3000.jsonl",
]

OUTPUT_DIR = Path("model")
OUTPUT_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────
# 1. Load tokenizer
# ─────────────────────────────────────────────
print(f"Loading tokenizer: {MODEL_ID}")
tokenizer = BertTokenizer.from_pretrained(MODEL_ID)

# ─────────────────────────────────────────────
# 2. Count all token occurrences across dataset
# ─────────────────────────────────────────────
token_counter = Counter()
label_set     = set()
total_examples = 0

print("\nScanning all dataset splits...")
for data_file in DATA_FILES:
    if not data_file.exists():
        print(f"  WARNING: {data_file} not found, skipping.")
        continue
    print(f"  Processing: {data_file.name}")
    with open(data_file, encoding="utf-8") as f:
        for line in tqdm(f, desc=f"  {data_file.stem}"):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            # Extract user input text
            # v5 dataset format: {"input": "...", "output": "...", ...}
            # or {"messages": [...]} — handle both
            input_text = None
            if "input" in record:
                input_text = record["input"]
            elif "messages" in record:
                for msg in record["messages"]:
                    if msg.get("role") == "user":
                        input_text = msg["content"]
                        break

            # Extract label/output
            if "output" in record:
                label_set.add(record["output"].strip())
            elif "messages" in record:
                for msg in record["messages"]:
                    if msg.get("role") == "assistant":
                        label_set.add(msg["content"].strip())

            if input_text is None:
                continue

            total_examples += 1
            tokens = tokenizer.tokenize(input_text[:200])  # truncate long inputs
            tokens = tokens[:MAX_SEQ_LEN - 2]  # leave room for [CLS] [SEP]
            token_counter.update(tokens)

print(f"\n  Total examples scanned  : {total_examples:,}")
print(f"  Unique WordPiece tokens : {len(token_counter):,}")
print(f"  Unique output labels    : {len(label_set):,}")

# ─────────────────────────────────────────────
# 3. Build pruned vocab
# ─────────────────────────────────────────────

# Mandatory special tokens — always include
special_tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
special_ids    = [tokenizer.vocab[t] for t in special_tokens]

# Top-N most frequent tokens from dataset
most_common = token_counter.most_common(TOP_N_TOKENS)
common_token_ids = []
for token, count in most_common:
    if token in tokenizer.vocab:
        common_token_ids.append(tokenizer.vocab[token])

# Merge specials + common (deduplicated, sorted)
all_keep_ids = sorted(set(special_ids + common_token_ids))

print(f"\n── Pruned Vocabulary Stats ───────────────────────────")
print(f"  Original vocabulary size      : {tokenizer.vocab_size:,}")
print(f"  Special tokens kept           : {len(special_ids)}")
print(f"  Most-common dataset tokens    : {len(common_token_ids)}")
print(f"  Final pruned vocabulary size  : {len(all_keep_ids)}")
reduction = (1 - len(all_keep_ids) / tokenizer.vocab_size) * 100
print(f"  Vocabulary reduction          : {reduction:.1f}%")

# Embedding size estimates
orig_emb_params   = tokenizer.vocab_size * 128
pruned_emb_params = len(all_keep_ids) * 128
print(f"\n  Original embedding params     : {orig_emb_params:,}  ({orig_emb_params*0.5/1024:.1f} KB in INT4)")
print(f"  Pruned embedding params       : {pruned_emb_params:,}  ({pruned_emb_params*0.5/1024:.1f} KB in INT4)")
print(f"  Embedding savings             : {(orig_emb_params - pruned_emb_params) * 0.5 / 1024:.1f} KB")

# ─────────────────────────────────────────────
# 4. Build new ID → old_ID map (for Colab model surgery)
# ─────────────────────────────────────────────
# new_id_to_old_id[new_token_index] = original_token_id_in_bert_vocab
new_id_to_old_id = {new_id: old_id for new_id, old_id in enumerate(all_keep_ids)}
old_id_to_new_id = {old_id: new_id for new_id, old_id in new_id_to_old_id.items()}

# Token name map (for readability)
inv_vocab = {v: k for k, v in tokenizer.vocab.items()}
pruned_token_to_new_id = {inv_vocab[old_id]: new_id for new_id, old_id in new_id_to_old_id.items()}

# ─────────────────────────────────────────────
# 5. Save outputs
# ─────────────────────────────────────────────
# (a) List of old token IDs to keep (used in Colab to slice embedding matrix)
out_ids = OUTPUT_DIR / "vocab_pruned_ids.json"
with open(out_ids, "w") as f:
    json.dump(all_keep_ids, f)
print(f"\n  Saved: {out_ids}")

# (b) new_token_string → new_id (for local tokenizer reconstruction on ESP32)
out_tokens = OUTPUT_DIR / "vocab_pruned_tokens.json"
with open(out_tokens, "w") as f:
    json.dump(pruned_token_to_new_id, f, ensure_ascii=False, indent=2)
print(f"  Saved: {out_tokens}")

# (c) old→new ID map (used inside Colab fine-tuning to remap tokenized inputs)
out_map = OUTPUT_DIR / "vocab_old_to_new_id.json"
with open(out_map, "w") as f:
    json.dump({str(k): v for k, v in old_id_to_new_id.items()}, f)
print(f"  Saved: {out_map}")

# (d) Label set
sorted_labels = sorted(label_set)
label_to_id   = {label: i for i, label in enumerate(sorted_labels)}
out_labels = OUTPUT_DIR / "label_map.json"
with open(out_labels, "w") as f:
    json.dump(label_to_id, f, ensure_ascii=False, indent=2)
print(f"  Saved: {out_labels}  ({len(label_to_id)} unique labels)")

# (e) Human-readable report
report_lines = [
    "VOCABULARY PRUNING REPORT",
    f"Model: {MODEL_ID}",
    f"Dataset: v5 leakage-controlled",
    f"Total examples scanned: {total_examples:,}",
    "",
    f"Original vocab size : {tokenizer.vocab_size:,}",
    f"Pruned vocab size   : {len(all_keep_ids):,}",
    f"Vocab reduction     : {reduction:.1f}%",
    "",
    "Top-50 most frequent tokens in dataset:",
]
for token, count in most_common[:50]:
    report_lines.append(f"  {count:>8,}  {token}")

out_report = OUTPUT_DIR / "vocab_report.txt"
with open(out_report, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))
print(f"  Saved: {out_report}")

print()
print("="*60)
print("Next step: Upload the following to your Google Colab:")
print("  1. model/vocab_pruned_ids.json")
print("  2. model/vocab_old_to_new_id.json")
print("  3. model/label_map.json")
print("  4. data/data_v5_leakage_controlled/*.jsonl  (or mount Google Drive)")
print("  5. colab/bert_tiny_train_quant.py           (Colab notebook)")
print("="*60)
