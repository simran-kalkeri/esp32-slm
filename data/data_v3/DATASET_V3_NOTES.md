# Washing Machine SLM Dataset v3 Notes

## Why the attached dataset should not be the final training set

- It is valid JSONL and uses a consistent output schema.
- It has 14,000 rows, but only 79 unique target JSON outputs.
- Exact input leakage exists across splits:
  - train vs validation: 680 overlapping inputs
  - train vs test: 846 overlapping inputs
  - validation vs test: 395 overlapping inputs
- Some synthetic artifacts appear in the text, for example repeated phrases such as "for this one for this one" and corrupted temperature text.

This makes validation/test accuracy look better than real generalization.

## What v3 changes

- Generates 30,000 total examples:
  - `data/washing_machine_synthetic_v3_train_24000.jsonl`
  - `data/washing_machine_synthetic_v3_validation_3000.jsonl`
  - `data/washing_machine_synthetic_v3_test_3000.jsonl`
- Uses the same broad semantic schema as the previous dataset.
- Has zero exact input overlap between train, validation, and test.
- Raises semantic target diversity:
  - train has 5,218 unique target JSON outputs.
- Covers:
  - start-cycle commands
  - program selection
  - temperature, spin, water level, duration
  - soak, rinse, dry
  - enable/disable options
  - status/program/time queries
  - negation and constraints
  - explicit corrections such as "not hot, use cold instead"
  - conversational and ASR-like phrasing
  - Indian English-style variants such as "yaar"

## Generated files

- Generator: `generate_washing_machine_dataset_v3.py`
- Review: `data/washing_machine_synthetic_v3_review.txt`

Regenerate with:

```bash
python generate_washing_machine_dataset_v3.py
```

## Stronger leakage-controlled dataset

Use v5 for fine-tuning/evaluation:

- Generator: `generate_washing_machine_dataset_v5_leakage_controlled.py`
- Train: `data_v5_leakage_controlled/washing_machine_synthetic_v5_train_24000.jsonl`
- Validation: `data_v5_leakage_controlled/washing_machine_synthetic_v5_validation_3000.jsonl`
- Test: `data_v5_leakage_controlled/washing_machine_synthetic_v5_test_3000.jsonl`
- Leakage report: `data_v5_leakage_controlled/washing_machine_synthetic_v5_leakage_report.txt`

v5 split policy:

- Exact input overlap across train/validation/test: `0`.
- `START_CYCLE` semantic target overlap across train/validation/test: `0`.
- Complex `START_CYCLE` target overlap across train/validation/test: `0`.
- Each split uses a separate language-template family.
- Atomic and finite single-slot labels can repeat across splits because labels such as `PAUSE`, `QUERY_STATUS`, or `SET_TEMPERATURE=40` are the actual labels the model must learn and evaluate.

Regenerate with:

```bash
python generate_washing_machine_dataset_v5_leakage_controlled.py
```

## Model recommendation

Use a pretrained SLM as the training baseline, but do not assume a full decoder-only SLM can run directly on a normal ESP32 dev kit.

Recommended baseline:

1. Fine-tune `Qwen2.5-0.5B-Instruct` first.
2. Try `SmolLM2-360M-Instruct` if the 0.5B model is too heavy.
3. Use the trained SLM as either:
   - the final model if inference runs on a gateway/phone/local Linux device, or
   - a teacher model to distill a much smaller intent/slot parser for ESP32.

## ESP32 recommendation

If staying in the ESP32 family, use an ESP32-S3 board with PSRAM, preferably:

- `ESP32-S3-DevKitC-1-N32R16V`
- 32 MB flash
- 16 MB PSRAM

A classic ESP32 dev kit is fine for relays, sensors, buttons, Wi-Fi, BLE, and deterministic control, but not for a meaningful pretrained SLM.
