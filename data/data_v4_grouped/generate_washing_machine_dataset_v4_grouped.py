import argparse
import copy
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from generate_washing_machine_dataset_v3 import (
    LOAD_TO_PROGRAM,
    LOAD_TYPES,
    OPTIONS,
    PROGRAMS,
    SCHEMA_KEYS,
    SOIL_PHRASES,
    SPINS,
    STAIN_PHRASES,
    TEMPERATURES,
    WATER_LEVELS,
    base_output,
    normalize_output,
)


SPLIT_STYLE = {
    "train": {
        "prefix": ["", "please ", "can you ", "could you ", "for this load, "],
        "start": ["start the washing machine", "start a wash", "run the wash", "begin the cycle"],
        "program": ["use {x}", "put it on {x}", "select {x}"],
        "temp": ["at {x}", "use {x}", "set water to {x}"],
        "spin": ["with {x}", "set spin to {x}", "use {x}"],
    },
    "validation": {
        "prefix": ["", "hey, ", "ok, ", "actually ", "for these clothes, "],
        "start": ["get the laundry going", "wash this load", "put these clothes to wash", "start this cycle"],
        "program": ["make it {x}", "choose {x}", "keep it on {x}"],
        "temp": ["keep it {x}", "make the wash {x}", "water should be {x}"],
        "spin": ["spin should be {x}", "keep spin at {x}", "make the spin {x}"],
    },
    "test": {
        "prefix": ["", "uh ", "um ", "yaar ", "listen, "],
        "start": ["do the wash", "take care of these clothes", "get this load done", "run the machine"],
        "program": ["I want {x}", "go with {x}", "{x} should work"],
        "temp": ["not too fancy, {x}", "water around {x}", "keep the water side {x}"],
        "spin": ["spin side {x}", "for spinning use {x}", "{x} spin is fine"],
    },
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


CONTROL_TEXT = {
    "train": {
        "PAUSE": ["pause it", "pause the machine", "hold the wash"],
        "RESUME": ["resume it", "continue the wash", "carry on"],
        "STOP": ["stop the machine", "stop the wash", "end the cycle"],
        "CANCEL": ["cancel the cycle", "cancel this wash", "clear the program"],
        "QUERY_STATUS": ["what is the status", "is it running", "where is it in the cycle"],
        "QUERY_REMAINING_TIME": ["how much time is left", "time remaining", "when will it finish"],
        "QUERY_PROGRAM": ["which program is selected", "what cycle is running", "what mode is it on"],
    },
    "validation": {
        "PAUSE": ["keep it on hold", "pause for now", "temporarily stop the cycle"],
        "RESUME": ["start again from pause", "continue from where it stopped", "unpause it"],
        "STOP": ["shut this wash down", "finish this cycle now", "stop everything"],
        "CANCEL": ["remove the selected cycle", "drop this wash plan", "cancel the current setting"],
        "QUERY_STATUS": ["check the machine", "tell me what stage it is on", "has the wash started"],
        "QUERY_REMAINING_TIME": ["how long more", "how many minutes are pending", "is it almost done"],
        "QUERY_PROGRAM": ["tell me the chosen wash", "which cycle did I set", "what program is active"],
    },
    "test": {
        "PAUSE": ["hold on with the washing", "stop for a bit", "pause this load midway"],
        "RESUME": ["let it continue now", "make it carry on", "start it back up"],
        "STOP": ["kill the current wash", "make it stop now", "end this washing job"],
        "CANCEL": ["undo this cycle choice", "don't continue with this program", "wipe the wash setting"],
        "QUERY_STATUS": ["what's happening inside", "machine is doing what now", "where has it reached"],
        "QUERY_REMAINING_TIME": ["more minutes how many", "finish time?", "how far from done"],
        "QUERY_PROGRAM": ["it is on which wash", "what wash mode did we pick", "which setting is selected"],
    },
}


def canon(text):
    text = re.sub(r"\s+", " ", text).strip()
    text = text.replace(" ,", ",").replace(" .", ".")
    text = re.sub(r"([.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
    return text[:1].upper() + text[1:]


def output_key(out):
    return json.dumps(out, sort_keys=True, separators=(",", ":"))


def semantic_signature(out):
    filled = []
    for key in SCHEMA_KEYS:
        value = out[key]
        if key == "intent":
            continue
        if value not in (None, "UNSPECIFIED", [], {}):
            filled.append(f"{key}={json.dumps(value, sort_keys=True)}")
    return out["intent"] + "|" + "|".join(filled)


def make_out(intent, **kwargs):
    out = base_output(intent)
    for key, value in kwargs.items():
        out[key] = value
    return normalize_output(out)


def build_semantic_pool(seed, target=9000):
    rng = random.Random(seed)
    pool = {}

    def add(out):
        pool[output_key(out)] = out

    for intent in ATOMIC_INTENTS:
        add(make_out(intent))

    for program in PROGRAMS:
        add(make_out("SELECT_PROGRAM", program_concept=program, program_source="USER"))

    for temp in TEMPERATURES:
        add(make_out("SET_TEMPERATURE", temperature=temp, temperature_source="USER"))
    for constraint in ["NOT_HOT", "NOT_COLD"]:
        add(make_out("SET_TEMPERATURE", temperature_constraint=constraint))

    for spin in SPINS:
        add(make_out("SET_SPIN_SPEED", spin_speed=spin, spin_speed_source="USER"))
    for constraint in ["NOT_HIGH", "NOT_LOW"]:
        add(make_out("SET_SPIN_SPEED", spin_speed_constraint=constraint))

    for water in WATER_LEVELS:
        add(make_out("SET_WATER_LEVEL", water_level=water, water_level_source="USER"))

    for mins in [10, 15, 20, 25, 30, 40, 45, 60, 90]:
        add(make_out("SET_WASH_DURATION", wash_duration=mins, wash_duration_source="USER"))

    for mins in [None, 10, 15, 20, 30, 45]:
        add(make_out("SET_SOAK", soak=True, soak_source="USER", soak_duration=mins))
    add(make_out("SET_SOAK", soak=False, soak_source="USER"))

    for count in [1, 2, 3]:
        add(make_out("SET_RINSE", rinse_count=count))

    for mins in [None, 10, 20, 30, 45, 60]:
        add(make_out("SET_DRY", dry=True, dry_source="USER", dry_duration=mins))
    add(make_out("SET_DRY", dry=False, dry_source="USER"))

    for option in OPTIONS:
        add(make_out("ENABLE_OPTION", options=[option]))
        add(make_out("DISABLE_OPTION", disabled_options=[option]))

    while len(pool) < target:
        out = base_output("START_CYCLE")
        if rng.random() < 0.58:
            program = rng.choice(list(PROGRAMS))
            out["program_concept"] = program
            out["program_source"] = "USER"
        if rng.random() < 0.35:
            load = rng.choice(list(LOAD_TYPES))
            out["load_type"] = load
            out["load_type_source"] = "USER"
            if out["program_concept"] is None:
                out["program_concept"] = LOAD_TO_PROGRAM.get(load)
                out["program_source"] = "INFERRED"
        if rng.random() < 0.35:
            soil = rng.choice(list(SOIL_PHRASES))
            out["soil_level"] = soil
            out["soil_level_source"] = "INFERRED"
            if soil == "HEAVY":
                out["constraints"]["cleaning_priority"] = "HIGH"
            if soil == "LIGHT":
                out["constraints"]["time_priority"] = "HIGH"
        if rng.random() < 0.18:
            stain = rng.choice(list(STAIN_PHRASES))
            out["stain_type"] = stain
            out["stain_type_source"] = "USER"
            out["options"].append("STAIN_REMOVAL")
            out["constraints"]["cleaning_priority"] = "HIGH"
        if rng.random() < 0.45:
            out["temperature"] = rng.choice(list(TEMPERATURES))
            out["temperature_source"] = "USER"
        elif rng.random() < 0.12:
            out["temperature_constraint"] = rng.choice(["NOT_HOT", "NOT_COLD"])
        if rng.random() < 0.40:
            out["spin_speed"] = rng.choice(list(SPINS))
            out["spin_speed_source"] = "USER"
        elif rng.random() < 0.18:
            out["spin_speed_constraint"] = rng.choice(["NOT_HIGH", "NOT_LOW"])
            if out["spin_speed_constraint"] == "NOT_HIGH":
                out["constraints"]["fabric_care_priority"] = "HIGH"
        if rng.random() < 0.22:
            out["water_level"] = rng.choice(list(WATER_LEVELS))
            out["water_level_source"] = "USER"
        if rng.random() < 0.25:
            out["wash_duration"] = rng.choice([10, 15, 20, 25, 30, 40, 45, 60, 90])
            out["wash_duration_source"] = "USER"
        if rng.random() < 0.18:
            opt = rng.choice(list(OPTIONS))
            out["options"].append(opt)
            if opt == "SOAK":
                out["soak"] = True
                out["soak_source"] = "USER"
                if rng.random() < 0.6:
                    out["soak_duration"] = rng.choice([10, 15, 20, 30])
        if rng.random() < 0.13:
            out["dry"] = True
            out["dry_source"] = "USER"
            if rng.random() < 0.5:
                out["dry_duration"] = rng.choice([10, 20, 30, 45])
        add(normalize_output(out))

    return list(pool.values())


def phrase_from(table, key, rng):
    return rng.choice(table[key])


def render(out, split, rng):
    style = SPLIT_STYLE[split]
    intent = out["intent"]
    prefix = rng.choice(style["prefix"])

    if intent in ATOMIC_INTENTS:
        return canon(prefix + rng.choice(CONTROL_TEXT[split][intent]))

    if intent == "SELECT_PROGRAM":
        x = phrase_from(PROGRAMS, out["program_concept"], rng)
        return canon(prefix + rng.choice(style["program"]).format(x=x))

    if intent == "SET_TEMPERATURE":
        if out["temperature"] is not None:
            x = phrase_from(TEMPERATURES, out["temperature"], rng)
            return canon(prefix + rng.choice(style["temp"]).format(x=x))
        return canon(prefix + ("don't use hot water" if out["temperature_constraint"] == "NOT_HOT" else "avoid cold water"))

    if intent == "SET_SPIN_SPEED":
        if out["spin_speed"] is not None:
            x = phrase_from(SPINS, out["spin_speed"], rng)
            return canon(prefix + rng.choice(style["spin"]).format(x=x))
        return canon(prefix + ("don't spin too hard" if out["spin_speed_constraint"] == "NOT_HIGH" else "don't use the lowest spin"))

    if intent == "SET_WATER_LEVEL":
        x = phrase_from(WATER_LEVELS, out["water_level"], rng)
        return canon(prefix + rng.choice(["set water level to {x}", "use {x}", "water should be {x}"]).format(x=x))

    if intent == "SET_WASH_DURATION":
        return canon(prefix + rng.choice([
            f"run it for {out['wash_duration']} minutes",
            f"wash time should be {out['wash_duration']} minutes",
            f"make the wash {out['wash_duration']} minutes",
        ]))

    if intent == "SET_SOAK":
        if out["soak"]:
            if out["soak_duration"] is None:
                return canon(prefix + rng.choice(["add soaking", "soak before washing", "use soak"]))
            return canon(prefix + rng.choice([
                f"soak for {out['soak_duration']} minutes",
                f"give it a {out['soak_duration']} minute soak",
            ]))
        return canon(prefix + rng.choice(["don't soak", "skip soaking", "no soak"]))

    if intent == "SET_RINSE":
        c = out["rinse_count"]
        return canon(prefix + rng.choice([f"rinse {c} time" + ("" if c == 1 else "s"), f"set rinses to {c}", f"use {c} rinses"]))

    if intent == "SET_DRY":
        if out["dry"]:
            if out["dry_duration"] is None:
                return canon(prefix + rng.choice(["dry after washing", "add drying", "spin dry after"]))
            return canon(prefix + rng.choice([f"dry for {out['dry_duration']} minutes", f"add {out['dry_duration']} minutes drying"]))
        return canon(prefix + rng.choice(["don't dry after", "skip drying", "no dry cycle"]))

    if intent in {"ENABLE_OPTION", "DISABLE_OPTION"}:
        option = (out["options"] or out["disabled_options"])[0]
        x = phrase_from(OPTIONS, option, rng)
        if intent == "ENABLE_OPTION":
            return canon(prefix + rng.choice([f"turn on {x}", f"enable {x}", f"add {x}"]))
        return canon(prefix + rng.choice([f"turn off {x}", f"disable {x}", f"no {x}", f"don't use {x}"]))

    parts = [rng.choice(style["start"])]
    if out["program_concept"] is not None:
        parts.append(rng.choice(style["program"]).format(x=phrase_from(PROGRAMS, out["program_concept"], rng)))
    if out["load_type"] is not None:
        parts.append("for " + phrase_from(LOAD_TYPES, out["load_type"], rng))
    if out["soil_level"] is not None:
        parts.append(phrase_from(SOIL_PHRASES, out["soil_level"], rng))
    if out["stain_type"] is not None:
        parts.append("with " + phrase_from(STAIN_PHRASES, out["stain_type"], rng))
    if out["temperature"] is not None:
        parts.append(rng.choice(style["temp"]).format(x=phrase_from(TEMPERATURES, out["temperature"], rng)))
    if out["temperature_constraint"] is not None:
        parts.append("don't use hot water" if out["temperature_constraint"] == "NOT_HOT" else "avoid cold water")
    if out["spin_speed"] is not None:
        parts.append(rng.choice(style["spin"]).format(x=phrase_from(SPINS, out["spin_speed"], rng)))
    if out["spin_speed_constraint"] is not None:
        parts.append("don't spin too hard" if out["spin_speed_constraint"] == "NOT_HIGH" else "avoid the lowest spin")
    if out["water_level"] is not None:
        parts.append("use " + phrase_from(WATER_LEVELS, out["water_level"], rng))
    if out["wash_duration"] is not None:
        parts.append(f"for {out['wash_duration']} minutes")
    for option in out["options"]:
        parts.append("add " + phrase_from(OPTIONS, option, rng))
    if out["dry"]:
        parts.append(f"dry for {out['dry_duration']} minutes" if out["dry_duration"] else "dry after")
    return canon(prefix + ". ".join(parts))


def split_semantics(pool, seed):
    rng = random.Random(seed)
    atomic = [out for out in pool if out["intent"] in ATOMIC_INTENTS]
    slotted = [out for out in pool if out["intent"] not in ATOMIC_INTENTS]
    rng.shuffle(slotted)
    n = len(slotted)
    train = slotted[: int(n * 0.80)] + atomic
    validation = slotted[int(n * 0.80) : int(n * 0.90)] + copy.deepcopy(atomic)
    test = slotted[int(n * 0.90) :] + copy.deepcopy(atomic)
    return {"train": train, "validation": validation, "test": test}


def generate_rows(scenarios, split, count, seed):
    rng = random.Random(seed)
    rows = []
    used_inputs = set()
    attempts = 0
    while len(rows) < count:
        attempts += 1
        if attempts > count * 400:
            raise RuntimeError(f"could not generate enough rows for {split}")
        out = rng.choice(scenarios)
        text = render(out, split, rng)
        if rng.random() < 0.24:
            text += rng.choice([" please", " now", " for this load", ""])
            text = canon(text)
        if rng.random() < 0.55 and text[-1] not in ".?!":
            text += rng.choice([".", "?"])
        key = text.casefold()
        if key in used_inputs:
            continue
        used_inputs.add(key)
        rows.append({"input": text, "output": out})
    return rows


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def leakage_report(rows_by_split, scenario_by_split):
    lines = []
    all_inputs = {k: {r["input"].casefold() for r in v} for k, v in rows_by_split.items()}
    all_outputs = {k: {output_key(r["output"]) for r in v} for k, v in rows_by_split.items()}
    slotted_outputs = {
        k: {output_key(r["output"]) for r in v if r["output"]["intent"] not in ATOMIC_INTENTS}
        for k, v in rows_by_split.items()
    }
    all_signatures = {k: {semantic_signature(r["output"]) for r in v} for k, v in rows_by_split.items()}

    for split, rows in rows_by_split.items():
        outputs = [output_key(r["output"]) for r in rows]
        lines.append(f"== {split} ==")
        lines.append(f"rows: {len(rows)}")
        lines.append(f"unique_inputs: {len(all_inputs[split])}")
        lines.append(f"unique_outputs: {len(set(outputs))}")
        lines.append(f"semantic_scenarios_available_to_split: {len(scenario_by_split[split])}")
        lines.append("intent_counts:")
        for intent, count in Counter(r["output"]["intent"] for r in rows).most_common():
            lines.append(f"  {intent}: {count}")
        lines.append("")

    names = list(rows_by_split)
    lines.append("== leakage_checks ==")
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            lines.append(f"{left} vs {right} exact_input_overlap: {len(all_inputs[left] & all_inputs[right])}")
            lines.append(f"{left} vs {right} exact_output_overlap_all: {len(all_outputs[left] & all_outputs[right])}")
            lines.append(f"{left} vs {right} exact_output_overlap_slotted_only: {len(slotted_outputs[left] & slotted_outputs[right])}")
            lines.append(f"{left} vs {right} semantic_signature_overlap_all: {len(all_signatures[left] & all_signatures[right])}")
    lines.append("")
    lines.append("Note: atomic intents such as PAUSE and QUERY_STATUS have only one correct JSON output.")
    lines.append("They intentionally appear in every split, but each split uses a separate language/template family.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data_v4_grouped")
    parser.add_argument("--train", type=int, default=24000)
    parser.add_argument("--validation", type=int, default=3000)
    parser.add_argument("--test", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=20260916)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pool = build_semantic_pool(args.seed, target=9000)
    scenarios = split_semantics(pool, args.seed + 10)
    rows = {
        "train": generate_rows(scenarios["train"], "train", args.train, args.seed + 101),
        "validation": generate_rows(scenarios["validation"], "validation", args.validation, args.seed + 102),
        "test": generate_rows(scenarios["test"], "test", args.test, args.seed + 103),
    }

    write_jsonl(out_dir / "washing_machine_synthetic_v4_train_24000.jsonl", rows["train"])
    write_jsonl(out_dir / "washing_machine_synthetic_v4_validation_3000.jsonl", rows["validation"])
    write_jsonl(out_dir / "washing_machine_synthetic_v4_test_3000.jsonl", rows["test"])
    report = leakage_report(rows, scenarios)
    (out_dir / "washing_machine_synthetic_v4_leakage_report.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
