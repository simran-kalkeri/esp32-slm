import argparse
import copy
import json
import random
import re
from collections import Counter
from pathlib import Path


SCHEMA_KEYS = [
    "intent",
    "program_concept",
    "program_source",
    "load_type",
    "load_type_source",
    "soil_level",
    "soil_level_source",
    "stain_type",
    "stain_type_source",
    "temperature",
    "temperature_source",
    "temperature_constraint",
    "spin_speed",
    "spin_speed_source",
    "spin_speed_constraint",
    "water_level",
    "water_level_source",
    "water_level_constraint",
    "wash_duration",
    "wash_duration_source",
    "soak",
    "soak_source",
    "soak_duration",
    "rinse_count",
    "dry",
    "dry_source",
    "dry_duration",
    "options",
    "disabled_options",
    "constraints",
]


PROGRAMS = {
    "NORMAL": ["normal wash", "regular cycle", "daily wash", "standard program"],
    "QUICK": ["quick wash", "fast wash", "short cycle", "swift wash", "express cycle"],
    "COTTON": ["cotton cycle", "cotton wash", "program for cotton clothes"],
    "SYNTHETIC": ["synthetic cycle", "synthetics program", "wash for synthetic clothes"],
    "DELICATE": ["delicate cycle", "delicates program", "gentle delicate wash"],
    "GENTLE": ["gentle wash", "soft wash", "careful cycle", "mild cycle"],
    "WOOL": ["wool cycle", "woollens program", "sweater wash"],
    "JEANS": ["jeans program", "denim wash", "cycle for jeans"],
    "MIXED": ["mixed load", "mixed clothes cycle", "mixed fabric wash"],
    "HEAVY": ["heavy wash", "intensive cycle", "deep clean program", "strong wash"],
    "RINSE": ["rinse cycle", "rinse only", "just rinse"],
    "SPIN": ["spin cycle", "spin only", "just spin"],
    "DRAIN": ["drain cycle", "drain only", "empty the water"],
    "DRY": ["dry cycle", "drying program", "spin dry"],
    "DRUM_CLEAN": ["drum clean", "tub clean", "clean the drum"],
}


LOAD_TYPES = {
    "COTTON": ["cotton clothes", "bedsheets", "towels", "cotton load"],
    "SYNTHETIC": ["synthetic clothes", "sports t-shirts", "polyester clothes"],
    "DELICATE": ["delicate clothes", "fragile clothes", "silk clothes", "light sarees"],
    "WOOL": ["woollens", "sweaters", "wool clothes"],
    "JEANS": ["jeans", "denim", "heavy pants"],
    "MIXED": ["mixed clothes", "mixed laundry", "different fabrics"],
    "BABY_CLOTHES": ["baby clothes", "infant clothes", "kids clothes"],
}


LOAD_TO_PROGRAM = {
    "COTTON": "COTTON",
    "SYNTHETIC": "SYNTHETIC",
    "DELICATE": "GENTLE",
    "WOOL": "WOOL",
    "JEANS": "JEANS",
    "MIXED": "MIXED",
    "BABY_CLOTHES": "GENTLE",
}


SOIL_PHRASES = {
    "LIGHT": ["barely dirty", "lightly used", "not too dirty", "just freshen them up"],
    "NORMAL": ["normal dirty", "regular laundry", "usual dirt"],
    "HEAVY": ["very dirty", "heavily soiled", "muddy", "properly dirty", "stubborn dirt"],
}


STAIN_PHRASES = {
    "OIL": ["oil stains", "grease marks", "cooking oil stains"],
    "FOOD": ["food stains", "sauce marks", "curry stains"],
    "DIRT": ["dirt marks", "mud stains", "dusty stains"],
    "SWEAT": ["sweat smell", "sweat stains", "gym smell"],
}


TEMPERATURES = {
    "COLD": ["cold water", "cold wash", "no heat", "room temperature water"],
    "WARM": ["warm water", "warm wash", "lukewarm water"],
    20: ["20 degrees", "twenty degrees", "20 celsius"],
    30: ["30 degrees", "thirty degrees", "30 celsius"],
    40: ["40 degrees", "forty degrees", "40 celsius"],
    60: ["60 degrees", "sixty degrees", "60 celsius"],
}


SPINS = {
    "LOW": ["low spin", "gentle spin", "slow spin"],
    "MEDIUM": ["medium spin", "normal spin"],
    "HIGH": ["high spin", "strong spin", "fast spin"],
    400: ["400 rpm", "four hundred rpm"],
    600: ["600 rpm", "six hundred rpm"],
    800: ["800 rpm", "eight hundred rpm"],
    1000: ["1000 rpm", "one thousand rpm"],
    1200: ["1200 rpm", "twelve hundred rpm"],
}


WATER_LEVELS = {
    "LOW": ["low water level", "less water", "minimum water"],
    "MEDIUM": ["medium water level", "normal water level"],
    "HIGH": ["high water level", "more water", "fill it well"],
    "AUTO": ["auto water level", "automatic water level", "let it choose the water"],
}


OPTIONS = {
    "STEAM": ["steam", "steam wash", "steam option"],
    "EXTRA_RINSE": ["extra rinse", "one more rinse", "additional rinse"],
    "PREWASH": ["prewash", "pre-wash", "wash before the main wash"],
    "STAIN_REMOVAL": ["stain removal", "stain mode", "stain treatment"],
    "SOAK": ["soak option", "soaking"],
    "DRUM_CLEAN": ["drum clean", "tub clean"],
    "CHILD_LOCK": ["child lock", "lock the controls"],
}


CONTROL_INTENTS = {
    "PAUSE": ["pause it", "hold the wash", "stop it temporarily", "pause the machine"],
    "RESUME": ["resume it", "continue the wash", "start it again from pause", "carry on"],
    "STOP": ["stop the machine", "stop the wash", "end this cycle", "switch off the wash"],
    "CANCEL": ["cancel the cycle", "cancel this wash", "forget this program", "clear the current cycle"],
}


QUERY_INTENTS = {
    "QUERY_STATUS": ["what is the status", "is it running", "where is it in the cycle", "check the washing machine"],
    "QUERY_REMAINING_TIME": ["how much time is left", "time remaining", "when will it finish", "how long more"],
    "QUERY_PROGRAM": ["which program is selected", "what cycle is running", "what mode is it on", "which wash did I choose"],
}


PREFIXES = [
    "",
    "please ",
    "can you ",
    "could you ",
    "hey, ",
    "ok, ",
    "actually ",
    "for this load, ",
    "for these clothes, ",
]


SUFFIXES = [
    "",
    " please",
    " for this load",
    " on this cycle",
    " if possible",
    " now",
]


FILLERS = ["uh ", "um ", "yaar ", "just "]


def base_output(intent):
    return {
        "intent": intent,
        "program_concept": None,
        "program_source": "UNSPECIFIED",
        "load_type": None,
        "load_type_source": "UNSPECIFIED",
        "soil_level": None,
        "soil_level_source": "UNSPECIFIED",
        "stain_type": None,
        "stain_type_source": "UNSPECIFIED",
        "temperature": None,
        "temperature_source": "UNSPECIFIED",
        "temperature_constraint": None,
        "spin_speed": None,
        "spin_speed_source": "UNSPECIFIED",
        "spin_speed_constraint": None,
        "water_level": None,
        "water_level_source": "UNSPECIFIED",
        "water_level_constraint": None,
        "wash_duration": None,
        "wash_duration_source": "UNSPECIFIED",
        "soak": None,
        "soak_source": "UNSPECIFIED",
        "soak_duration": None,
        "rinse_count": None,
        "dry": None,
        "dry_source": "UNSPECIFIED",
        "dry_duration": None,
        "options": [],
        "disabled_options": [],
        "constraints": {},
    }


def canonical_text(text):
    text = re.sub(r"\s+", " ", text).strip()
    text = text.replace(" ,", ",").replace(" .", ".")
    if not text:
        return text
    text = text[0].upper() + text[1:]
    return re.sub(r"([.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)


def decorate(rng, core):
    prefix = rng.choice(PREFIXES)
    suffix = rng.choice(SUFFIXES)
    question_start = ("what ", "which ", "where ", "when ", "how ", "is ")
    if core.lower().startswith(question_start) and prefix in {"can you ", "could you "}:
        prefix = rng.choice(["", "please "])
    if prefix == "please " and suffix == " please":
        suffix = ""
    if prefix in {"for this load, ", "for these clothes, "} and suffix == " for this load":
        suffix = ""
    if rng.random() < 0.06:
        prefix = rng.choice(FILLERS) + prefix
    text = canonical_text(prefix + core + suffix)
    if rng.random() < 0.78 and text[-1] not in ".?!":
        text += rng.choice([".", ".", "?", ""])
    return text


def set_program(out, concept, source="USER"):
    out["program_concept"] = concept
    out["program_source"] = source


def set_load(out, load_type, source="USER", infer_program=True):
    out["load_type"] = load_type
    out["load_type_source"] = source
    if infer_program and out["program_concept"] is None:
        out["program_concept"] = LOAD_TO_PROGRAM.get(load_type)
        out["program_source"] = "INFERRED"


def add_constraint(out, key, value="HIGH"):
    out["constraints"][key] = value


def choose_phrase(rng, table, key):
    return rng.choice(table[key])


def maybe_join(parts):
    parts = [p for p in parts if p]
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return parts[0] + " and " + parts[1]
    return ", ".join(parts[:-1]) + ", and " + parts[-1]


def random_start_entry(rng):
    out = base_output("START_CYCLE")
    opening = rng.choice([
        "start the washing machine",
        "start a wash",
        "run the wash",
        "get the laundry going",
        "begin the cycle",
        "wash these clothes",
        "put these clothes to wash",
    ])
    parts = []

    mode = rng.random()
    if mode < 0.36:
        concept = rng.choice(list(PROGRAMS))
        phrase = choose_phrase(rng, PROGRAMS, concept)
        parts.append("use " + phrase if rng.random() < 0.5 else "put it on " + phrase)
        set_program(out, concept, "USER")
    elif mode < 0.64:
        load = rng.choice(list(LOAD_TYPES))
        phrase = choose_phrase(rng, LOAD_TYPES, load)
        parts.append("these are " + phrase if rng.random() < 0.5 else "for " + phrase)
        set_load(out, load, "USER", infer_program=True)

    if rng.random() < 0.24:
        soil = rng.choice(list(SOIL_PHRASES))
        parts.append(rng.choice(SOIL_PHRASES[soil]))
        out["soil_level"] = soil
        out["soil_level_source"] = "INFERRED"
        if soil == "HEAVY":
            add_constraint(out, "cleaning_priority", "HIGH")
        elif soil == "LIGHT":
            add_constraint(out, "time_priority", "HIGH")

    if rng.random() < 0.13:
        stain = rng.choice(list(STAIN_PHRASES))
        parts.append(rng.choice(STAIN_PHRASES[stain]))
        out["stain_type"] = stain
        out["stain_type_source"] = "USER"
        out["options"].append("STAIN_REMOVAL")
        add_constraint(out, "cleaning_priority", "HIGH")

    if rng.random() < 0.34:
        temp = rng.choice(list(TEMPERATURES))
        temp_phrase = choose_phrase(rng, TEMPERATURES, temp)
        parts.append(("using " if temp in {"COLD", "WARM"} else "at ") + temp_phrase)
        out["temperature"] = temp
        out["temperature_source"] = "USER"
    elif rng.random() < 0.09:
        constraint = rng.choice(["NOT_HOT", "NOT_COLD"])
        parts.append("don't use hot water" if constraint == "NOT_HOT" else "don't make it cold")
        out["temperature_constraint"] = constraint

    if rng.random() < 0.28:
        spin = rng.choice(list(SPINS))
        parts.append("with " + choose_phrase(rng, SPINS, spin))
        out["spin_speed"] = spin
        out["spin_speed_source"] = "USER"
    elif rng.random() < 0.12:
        constraint = rng.choice(["NOT_HIGH", "NOT_LOW"])
        parts.append("don't spin too hard" if constraint == "NOT_HIGH" else "don't use the lowest spin")
        out["spin_speed_constraint"] = constraint
        if constraint == "NOT_HIGH":
            add_constraint(out, "fabric_care_priority", "HIGH")

    if rng.random() < 0.16:
        water = rng.choice(list(WATER_LEVELS))
        parts.append("use " + choose_phrase(rng, WATER_LEVELS, water))
        out["water_level"] = water
        out["water_level_source"] = "USER"

    if rng.random() < 0.16:
        mins = rng.choice([15, 20, 30, 45, 60])
        parts.append(f"for {mins} minutes")
        out["wash_duration"] = mins
        out["wash_duration_source"] = "USER"

    if rng.random() < 0.14:
        option = rng.choice(["EXTRA_RINSE", "PREWASH", "STEAM", "SOAK"])
        parts.append("add " + rng.choice(OPTIONS[option]))
        out["options"].append(option)
        if option == "SOAK":
            out["soak"] = True
            out["soak_source"] = "USER"
            if rng.random() < 0.5:
                out["soak_duration"] = rng.choice([10, 15, 20, 30])

    if rng.random() < 0.11:
        out["dry"] = True
        out["dry_source"] = "USER"
        if rng.random() < 0.45:
            out["dry_duration"] = rng.choice([20, 30, 45])
            parts.append(f"dry for {out['dry_duration']} minutes")
        else:
            parts.append("dry them after")

    core = opening
    if parts:
        core += ". " + maybe_join(parts)
    return decorate(rng, core), out


def control_entry(rng, intent):
    out = base_output(intent)
    core = rng.choice(CONTROL_INTENTS[intent])
    if rng.random() < 0.2:
        core += " for now"
    return decorate(rng, core), out


def query_entry(rng, intent):
    out = base_output(intent)
    return decorate(rng, rng.choice(QUERY_INTENTS[intent])), out


def select_program_entry(rng):
    out = base_output("SELECT_PROGRAM")
    concept = rng.choice(list(PROGRAMS))
    phrase = choose_phrase(rng, PROGRAMS, concept)
    set_program(out, concept, "USER")
    core = rng.choice([
        f"select {phrase}",
        f"set the program to {phrase}",
        f"change the cycle to {phrase}",
        f"put it on {phrase}",
    ])
    return decorate(rng, core), out


def set_temperature_entry(rng):
    out = base_output("SET_TEMPERATURE")
    if rng.random() < 0.82:
        temp = rng.choice(list(TEMPERATURES))
        out["temperature"] = temp
        out["temperature_source"] = "USER"
        core = rng.choice([
            f"set temperature to {choose_phrase(rng, TEMPERATURES, temp)}",
            f"use {choose_phrase(rng, TEMPERATURES, temp)}",
            f"make the wash {choose_phrase(rng, TEMPERATURES, temp)}",
        ])
    else:
        constraint = rng.choice(["NOT_HOT", "NOT_COLD"])
        out["temperature_constraint"] = constraint
        core = "don't use hot water" if constraint == "NOT_HOT" else "don't use cold water"
    return decorate(rng, core), out


def set_spin_entry(rng):
    out = base_output("SET_SPIN_SPEED")
    if rng.random() < 0.78:
        spin = rng.choice(list(SPINS))
        out["spin_speed"] = spin
        out["spin_speed_source"] = "USER"
        core = rng.choice([
            f"set spin to {choose_phrase(rng, SPINS, spin)}",
            f"use {choose_phrase(rng, SPINS, spin)}",
            f"spin at {choose_phrase(rng, SPINS, spin)}",
        ])
    else:
        constraint = rng.choice(["NOT_HIGH", "NOT_LOW"])
        out["spin_speed_constraint"] = constraint
        core = "don't spin these too hard" if constraint == "NOT_HIGH" else "avoid the lowest spin"
    return decorate(rng, core), out


def set_water_entry(rng):
    out = base_output("SET_WATER_LEVEL")
    water = rng.choice(list(WATER_LEVELS))
    out["water_level"] = water
    out["water_level_source"] = "USER"
    core = rng.choice([
        f"set water level to {choose_phrase(rng, WATER_LEVELS, water)}",
        f"use {choose_phrase(rng, WATER_LEVELS, water)}",
        f"keep the water at {choose_phrase(rng, WATER_LEVELS, water)}",
    ])
    return decorate(rng, core), out


def set_duration_entry(rng):
    out = base_output("SET_WASH_DURATION")
    mins = rng.choice([10, 15, 20, 25, 30, 40, 45, 60, 90])
    out["wash_duration"] = mins
    out["wash_duration_source"] = "USER"
    core = rng.choice([
        f"run it for {mins} minutes",
        f"set wash time to {mins} minutes",
        f"make the wash {mins} minutes",
    ])
    return decorate(rng, core), out


def set_soak_entry(rng):
    out = base_output("SET_SOAK")
    if rng.random() < 0.8:
        out["soak"] = True
        out["soak_source"] = "USER"
        if rng.random() < 0.65:
            out["soak_duration"] = rng.choice([10, 15, 20, 30, 45])
            core = f"soak the clothes for {out['soak_duration']} minutes"
        else:
            core = "add a soak before washing"
    else:
        out["soak"] = False
        out["soak_source"] = "USER"
        core = "don't soak these clothes"
    return decorate(rng, core), out


def set_rinse_entry(rng):
    out = base_output("SET_RINSE")
    count = rng.choice([1, 2, 3])
    out["rinse_count"] = count
    core = rng.choice([
        f"rinse {count} time" + ("" if count == 1 else "s"),
        f"set rinses to {count}",
        "give it an extra rinse" if count == 2 else f"use {count} rinses",
    ])
    return decorate(rng, core), out


def set_dry_entry(rng):
    out = base_output("SET_DRY")
    if rng.random() < 0.78:
        out["dry"] = True
        out["dry_source"] = "USER"
        if rng.random() < 0.58:
            out["dry_duration"] = rng.choice([10, 20, 30, 45, 60])
            core = f"dry for {out['dry_duration']} minutes"
        else:
            core = "dry the clothes after washing"
    else:
        out["dry"] = False
        out["dry_source"] = "USER"
        core = "don't dry after the wash"
    return decorate(rng, core), out


def option_entry(rng, enable):
    out = base_output("ENABLE_OPTION" if enable else "DISABLE_OPTION")
    option = rng.choice(list(OPTIONS))
    phrase = rng.choice(OPTIONS[option])
    if enable:
        out["options"].append(option)
        core = rng.choice([f"turn on {phrase}", f"enable {phrase}", f"add {phrase}"])
    else:
        out["disabled_options"].append(option)
        core = rng.choice([f"turn off {phrase}", f"disable {phrase}", f"no {phrase}", f"don't use {phrase}"])
    return decorate(rng, core), out


def correction_entry(rng):
    out = base_output("START_CYCLE")
    temp = rng.choice(["COLD", "WARM", 30, 40])
    spin_constraint = rng.choice([None, "NOT_HIGH"])
    out["temperature"] = temp
    out["temperature_source"] = "USER"
    if spin_constraint:
        out["spin_speed_constraint"] = spin_constraint
        add_constraint(out, "fabric_care_priority", "HIGH")
    phrase = choose_phrase(rng, TEMPERATURES, temp)
    core = rng.choice([
        f"not hot, use {phrase} and start the wash",
        f"actually make it {phrase} and run it",
        f"use {phrase} instead and begin the cycle",
    ])
    if spin_constraint:
        core += ", don't spin too hard"
    return decorate(rng, core), out


GENERATORS = [
    ("START_CYCLE", random_start_entry, 0.36),
    ("SELECT_PROGRAM", select_program_entry, 0.07),
    ("SET_TEMPERATURE", set_temperature_entry, 0.07),
    ("SET_SPIN_SPEED", set_spin_entry, 0.07),
    ("SET_WATER_LEVEL", set_water_entry, 0.05),
    ("SET_WASH_DURATION", set_duration_entry, 0.06),
    ("SET_SOAK", set_soak_entry, 0.05),
    ("SET_RINSE", set_rinse_entry, 0.04),
    ("SET_DRY", set_dry_entry, 0.05),
    ("ENABLE_OPTION", lambda rng: option_entry(rng, True), 0.045),
    ("DISABLE_OPTION", lambda rng: option_entry(rng, False), 0.045),
    ("PAUSE", lambda rng: control_entry(rng, "PAUSE"), 0.025),
    ("RESUME", lambda rng: control_entry(rng, "RESUME"), 0.025),
    ("STOP", lambda rng: control_entry(rng, "STOP"), 0.025),
    ("CANCEL", lambda rng: control_entry(rng, "CANCEL"), 0.025),
    ("QUERY_STATUS", lambda rng: query_entry(rng, "QUERY_STATUS"), 0.025),
    ("QUERY_REMAINING_TIME", lambda rng: query_entry(rng, "QUERY_REMAINING_TIME"), 0.02),
    ("QUERY_PROGRAM", lambda rng: query_entry(rng, "QUERY_PROGRAM"), 0.02),
    ("CORRECTION", correction_entry, 0.025),
]


def normalize_output(out):
    out = copy.deepcopy(out)
    out["options"] = sorted(set(out["options"]))
    out["disabled_options"] = sorted(set(out["disabled_options"]))
    return {key: out[key] for key in SCHEMA_KEYS}


def make_example(rng):
    weights = [item[2] for item in GENERATORS]
    _, fn, _ = rng.choices(GENERATORS, weights=weights, k=1)[0]
    text, out = fn(rng)
    return {"input": text, "output": normalize_output(out)}


def generate_split(seed, count, used_inputs):
    rng = random.Random(seed)
    rows = []
    attempts = 0
    while len(rows) < count:
        attempts += 1
        if attempts > count * 200:
            raise RuntimeError("Could not generate enough unique examples")
        row = make_example(rng)
        key = row["input"].casefold()
        if key in used_inputs:
            continue
        used_inputs.add(key)
        rows.append(row)
    return rows


def validate_splits(splits):
    report = []
    all_inputs = {}
    for name, rows in splits.items():
        inputs = [row["input"] for row in rows]
        outputs = [json.dumps(row["output"], sort_keys=True) for row in rows]
        intents = Counter(row["output"]["intent"] for row in rows)
        report.append(f"== {name} ==")
        report.append(f"rows: {len(rows)}")
        report.append(f"unique_inputs: {len(set(inputs))}")
        report.append(f"unique_outputs: {len(set(outputs))}")
        report.append("intent_counts:")
        for intent, count in intents.most_common():
            report.append(f"  {intent}: {count}")
        field_counts = Counter()
        for row in rows:
            out = row["output"]
            for key, value in out.items():
                if key in {"intent", "constraints"}:
                    continue
                if value not in (None, "UNSPECIFIED", [], {}):
                    field_counts[key] += 1
            for key in out["constraints"]:
                field_counts[f"constraints.{key}"] += 1
        report.append("field_coverage:")
        for key, count in sorted(field_counts.items()):
            report.append(f"  {key}: {count}")
        report.append("")
        all_inputs[name] = set(s.casefold() for s in inputs)

    names = list(splits)
    report.append("== cross_split_exact_overlap ==")
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            report.append(f"{left} vs {right}: {len(all_inputs[left] & all_inputs[right])}")
    return "\n".join(report) + "\n"


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--train", type=int, default=24000)
    parser.add_argument("--validation", type=int, default=3000)
    parser.add_argument("--test", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=20260915)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    used_inputs = set()
    splits = {
        "train": generate_split(args.seed + 1, args.train, used_inputs),
        "validation": generate_split(args.seed + 2, args.validation, used_inputs),
        "test": generate_split(args.seed + 3, args.test, used_inputs),
    }

    write_jsonl(out_dir / "washing_machine_synthetic_v3_train_24000.jsonl", splits["train"])
    write_jsonl(out_dir / "washing_machine_synthetic_v3_validation_3000.jsonl", splits["validation"])
    write_jsonl(out_dir / "washing_machine_synthetic_v3_test_3000.jsonl", splits["test"])
    (out_dir / "washing_machine_synthetic_v3_review.txt").write_text(validate_splits(splits), encoding="utf-8")
    print(validate_splits(splits))


if __name__ == "__main__":
    main()
