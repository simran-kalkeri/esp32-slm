import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


DATASET_FILES = {
    "train": Path("data_v5_leakage_controlled/washing_machine_synthetic_v5_train_24000.jsonl"),
    "validation": Path("data_v5_leakage_controlled/washing_machine_synthetic_v5_validation_3000.jsonl"),
    "test": Path("data_v5_leakage_controlled/washing_machine_synthetic_v5_test_3000.jsonl"),
}


ATOMIC_INTENTS = {
    "PAUSE",
    "RESUME",
    "STOP",
    "CANCEL",
    "QUERY_STATUS",
    "QUERY_REMAINING_TIME",
    "QUERY_PROGRAM",
}


def stable_hash(value, length=16):
    if not isinstance(value, str):
        value = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def norm_text(text):
    return re.sub(r"\s+", " ", text.casefold()).strip()


def filled_fields(out):
    fields = []
    for key, value in out.items():
        if key == "intent":
            continue
        if value not in (None, "UNSPECIFIED", [], {}):
            fields.append(key)
    return fields


def semantic_group(out):
    if out["intent"] in ATOMIC_INTENTS:
        return f"atomic:{out['intent']}"
    if out["intent"] == "START_CYCLE":
        return "complex:start_cycle:" + stable_hash(out, 20)
    return "finite_slot:" + out["intent"] + ":" + stable_hash(out, 20)


def compact_value(value):
    if value in (None, [], {}):
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return str(value)


def read_rows():
    for split, path in DATASET_FILES.items():
        with path.open("r", encoding="utf-8") as f:
            for index, line in enumerate(f):
                row = json.loads(line)
                yield split, index, row


def main():
    out_dir = Path("metadata")
    out_dir.mkdir(exist_ok=True)

    metadata_path = out_dir / "washing_machine_synthetic_v5_metadata.csv"
    summary_path = out_dir / "washing_machine_synthetic_v5_summary.csv"

    fieldnames = [
        "split",
        "row_index",
        "input",
        "normalized_input_hash",
        "input_char_len",
        "input_word_len",
        "intent",
        "output_hash",
        "semantic_group",
        "is_atomic_intent",
        "filled_field_count",
        "filled_fields",
        "program_concept",
        "load_type",
        "soil_level",
        "stain_type",
        "temperature",
        "temperature_constraint",
        "spin_speed",
        "spin_speed_constraint",
        "water_level",
        "wash_duration",
        "soak",
        "soak_duration",
        "rinse_count",
        "dry",
        "dry_duration",
        "options",
        "disabled_options",
        "constraints",
    ]

    split_counts = Counter()
    intent_counts = Counter()
    split_intent_counts = Counter()
    split_inputs = defaultdict(set)
    split_outputs = defaultdict(set)
    split_start_outputs = defaultdict(set)

    with metadata_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for split, index, row in read_rows():
            text = row["input"]
            out = row["output"]
            out_hash = stable_hash(out)
            input_hash = stable_hash(norm_text(text))
            fields = filled_fields(out)

            split_counts[split] += 1
            intent_counts[out["intent"]] += 1
            split_intent_counts[(split, out["intent"])] += 1
            split_inputs[split].add(norm_text(text))
            split_outputs[split].add(out_hash)
            if out["intent"] == "START_CYCLE":
                split_start_outputs[split].add(out_hash)

            writer.writerow(
                {
                    "split": split,
                    "row_index": index,
                    "input": text,
                    "normalized_input_hash": input_hash,
                    "input_char_len": len(text),
                    "input_word_len": len(text.split()),
                    "intent": out["intent"],
                    "output_hash": out_hash,
                    "semantic_group": semantic_group(out),
                    "is_atomic_intent": str(out["intent"] in ATOMIC_INTENTS).lower(),
                    "filled_field_count": len(fields),
                    "filled_fields": "|".join(fields),
                    "program_concept": compact_value(out.get("program_concept")),
                    "load_type": compact_value(out.get("load_type")),
                    "soil_level": compact_value(out.get("soil_level")),
                    "stain_type": compact_value(out.get("stain_type")),
                    "temperature": compact_value(out.get("temperature")),
                    "temperature_constraint": compact_value(out.get("temperature_constraint")),
                    "spin_speed": compact_value(out.get("spin_speed")),
                    "spin_speed_constraint": compact_value(out.get("spin_speed_constraint")),
                    "water_level": compact_value(out.get("water_level")),
                    "wash_duration": compact_value(out.get("wash_duration")),
                    "soak": compact_value(out.get("soak")),
                    "soak_duration": compact_value(out.get("soak_duration")),
                    "rinse_count": compact_value(out.get("rinse_count")),
                    "dry": compact_value(out.get("dry")),
                    "dry_duration": compact_value(out.get("dry_duration")),
                    "options": compact_value(out.get("options")),
                    "disabled_options": compact_value(out.get("disabled_options")),
                    "constraints": compact_value(out.get("constraints")),
                }
            )

    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "split", "intent", "value"])
        writer.writeheader()
        for split, count in sorted(split_counts.items()):
            writer.writerow({"metric": "rows", "split": split, "intent": "", "value": count})
            writer.writerow({"metric": "unique_inputs", "split": split, "intent": "", "value": len(split_inputs[split])})
            writer.writerow({"metric": "unique_outputs", "split": split, "intent": "", "value": len(split_outputs[split])})
            writer.writerow(
                {
                    "metric": "unique_start_cycle_outputs",
                    "split": split,
                    "intent": "",
                    "value": len(split_start_outputs[split]),
                }
            )
        for (split, intent), count in sorted(split_intent_counts.items()):
            writer.writerow({"metric": "intent_count", "split": split, "intent": intent, "value": count})

        splits = sorted(split_counts)
        for i, left in enumerate(splits):
            for right in splits[i + 1 :]:
                writer.writerow(
                    {
                        "metric": "exact_input_overlap",
                        "split": f"{left}_vs_{right}",
                        "intent": "",
                        "value": len(split_inputs[left] & split_inputs[right]),
                    }
                )
                writer.writerow(
                    {
                        "metric": "output_hash_overlap",
                        "split": f"{left}_vs_{right}",
                        "intent": "",
                        "value": len(split_outputs[left] & split_outputs[right]),
                    }
                )
                writer.writerow(
                    {
                        "metric": "start_cycle_output_hash_overlap",
                        "split": f"{left}_vs_{right}",
                        "intent": "START_CYCLE",
                        "value": len(split_start_outputs[left] & split_start_outputs[right]),
                    }
                )

    print(f"Wrote {metadata_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
