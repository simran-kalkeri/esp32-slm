// Target metadata vocabularies and calibrated decoding thresholds for Experiment 3D.6.
// Generated from target_metadata.json and config_exp3d_6.json.

export const SCALAR_VOCABS: Record<string, readonly string[]> = {
  "intent": ["CANCEL", "DISABLE_OPTION", "ENABLE_OPTION", "PAUSE", "QUERY_PROGRAM", "QUERY_REMAINING_TIME", "QUERY_STATUS", "RESUME", "SELECT_PROGRAM", "SET_DRY", "SET_RINSE", "SET_SOAK", "SET_SPIN_SPEED", "SET_TEMPERATURE", "SET_WASH_DURATION", "SET_WATER_LEVEL", "START_CYCLE", "STOP"],
  "program_concept": ["<NULL>", "<UNK>", "\"COTTON\"", "\"DELICATE\"", "\"DRAIN\"", "\"DRUM_CLEAN\"", "\"DRY\"", "\"GENTLE\"", "\"HEAVY\"", "\"JEANS\"", "\"MIXED\"", "\"NORMAL\"", "\"QUICK\"", "\"RINSE\"", "\"SPIN\"", "\"SYNTHETIC\"", "\"WOOL\""],
  "program_source": ["<NULL>", "<UNK>", "\"INFERRED\"", "\"UNSPECIFIED\"", "\"USER\""],
  "load_type": ["<NULL>", "<UNK>", "\"BABY_CLOTHES\"", "\"COTTON\"", "\"DELICATE\"", "\"JEANS\"", "\"MIXED\"", "\"SYNTHETIC\"", "\"WOOL\""],
  "load_type_source": ["<NULL>", "<UNK>", "\"UNSPECIFIED\"", "\"USER\""],
  "soil_level": ["<NULL>", "<UNK>", "\"HEAVY\"", "\"LIGHT\"", "\"NORMAL\""],
  "soil_level_source": ["<NULL>", "<UNK>", "\"INFERRED\"", "\"UNSPECIFIED\""],
  "stain_type": ["<NULL>", "<UNK>", "\"DIRT\"", "\"FOOD\"", "\"OIL\"", "\"SWEAT\""],
  "stain_type_source": ["<NULL>", "<UNK>", "\"UNSPECIFIED\"", "\"USER\""],
  "temperature": ["<NULL>", "<UNK>", "\"COLD\"", "\"WARM\"", "20", "30", "40", "60"],
  "temperature_source": ["<NULL>", "<UNK>", "\"UNSPECIFIED\"", "\"USER\""],
  "temperature_constraint": ["<NULL>", "<UNK>", "\"NOT_COLD\"", "\"NOT_HOT\""],
  "spin_speed": ["<NULL>", "<UNK>", "\"HIGH\"", "\"LOW\"", "\"MEDIUM\"", "1000", "1200", "400", "600", "800"],
  "spin_speed_source": ["<NULL>", "<UNK>", "\"UNSPECIFIED\"", "\"USER\""],
  "spin_speed_constraint": ["<NULL>", "<UNK>", "\"NOT_HIGH\"", "\"NOT_LOW\""],
  "water_level": ["<NULL>", "<UNK>", "\"AUTO\"", "\"HIGH\"", "\"LOW\"", "\"MEDIUM\""],
  "water_level_source": ["<NULL>", "<UNK>", "\"UNSPECIFIED\"", "\"USER\""],
  "wash_duration": ["<NULL>", "<UNK>", "10", "15", "20", "25", "30", "40", "45", "60", "90"],
  "wash_duration_source": ["<NULL>", "<UNK>", "\"UNSPECIFIED\"", "\"USER\""],
  "soak": ["<NULL>", "<UNK>", "false", "true"],
  "soak_source": ["<NULL>", "<UNK>", "\"UNSPECIFIED\"", "\"USER\""],
  "soak_duration": ["<NULL>", "<UNK>", "10", "15", "20", "30", "45"],
  "rinse_count": ["<NULL>", "<UNK>", "1", "2", "3"],
  "dry": ["<NULL>", "<UNK>", "false", "true"],
  "dry_source": ["<NULL>", "<UNK>", "\"UNSPECIFIED\"", "\"USER\""],
  "dry_duration": ["<NULL>", "<UNK>", "10", "20", "30", "45", "60"],
};

export const MULTILABEL_VOCABS: Record<string, readonly string[]> = {
  "disabled_options": ["CHILD_LOCK", "DRUM_CLEAN", "EXTRA_RINSE", "PREWASH", "SOAK", "STAIN_REMOVAL", "STEAM"],
  "options": ["CHILD_LOCK", "DRUM_CLEAN", "EXTRA_RINSE", "PREWASH", "SOAK", "STAIN_REMOVAL", "STEAM"],
};

export const CONSTRAINT_VOCABS: Record<string, readonly string[]> = {
  "cleaning_priority": ["<ABSENT>", "<UNK>", "\"HIGH\""],
  "fabric_care_priority": ["<ABSENT>", "<UNK>", "\"HIGH\""],
  "time_priority": ["<ABSENT>", "<UNK>", "\"HIGH\""],
};

// Calibrated thresholds for Experiment 3D.6
export const OPTIONS_THRESHOLDS: Record<string, number> = {
  "CHILD_LOCK": 0.7,
  "DRUM_CLEAN": 0.75,
  "EXTRA_RINSE": 0.65,
  "PREWASH": 0.6,
  "SOAK": 0.7,
  "STAIN_REMOVAL": 0.4,
  "STEAM": 0.6
};

export const DISABLED_OPTIONS_THRESHOLD = 0.8;

export function normScalar(val: string): string | number | boolean | null {
  // Keep <UNK> as the literal class value, matching Python's norm_scalar.
  if (val === "<NULL>" || val === "<ABSENT>") return null;
  if (val === "true") return true;
  if (val === "false") return false;
  // If wrapped in double quotes
  if (val.startsWith('"') && val.endsWith('"')) {
    val = val.slice(1, -1);
  }
  const n = Number(val);
  if (!isNaN(n) && val.trim() !== "") return n;
  return val;
}
