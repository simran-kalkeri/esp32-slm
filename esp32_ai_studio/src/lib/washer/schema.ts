// Appliance schema, output parsing and safety validation.
// Pure functions — no browser APIs — so they can be unit tested.

export const PROGRAMS = ["cotton", "synthetics", "delicates", "wool", "mixed", "quick", "eco"] as const;
export const TEMPERATURES = [0, 20, 30, 40, 60, 90] as const;
export const SPINS = [0, 400, 800, 1000, 1200, 1400] as const;
export const INTENSITIES = ["gentle", "normal", "intensive"] as const;

export type Program = (typeof PROGRAMS)[number];
export type Intensity = (typeof INTENSITIES)[number];

export interface WasherSettings {
  program: Program;
  temperature: number;
  spin: number;
  intensity: Intensity;
  prewash: boolean;
  extraRinse: boolean;
}

export const DEFAULT_SETTINGS: WasherSettings = {
  program: "mixed",
  temperature: 30,
  spin: 1000,
  intensity: "normal",
  prewash: false,
  extraRinse: false,
};

/** Max temperature / spin each program physically supports. */
export const PROGRAM_LIMITS: Record<Program, { maxTemp: number; maxSpin: number }> = {
  cotton: { maxTemp: 90, maxSpin: 1400 },
  synthetics: { maxTemp: 60, maxSpin: 1200 },
  delicates: { maxTemp: 40, maxSpin: 800 },
  wool: { maxTemp: 40, maxSpin: 800 },
  mixed: { maxTemp: 60, maxSpin: 1400 },
  quick: { maxTemp: 40, maxSpin: 1200 },
  eco: { maxTemp: 60, maxSpin: 1400 },
};

export const SYSTEM_PROMPT = `You control a front-loading washing machine. Convert the user's request into ONE JSON object and nothing else.
Keys:
"program": one of ${PROGRAMS.join(", ")}
"temperature": one of ${TEMPERATURES.join(", ")} (degrees C, 0 = cold)
"spin": one of ${SPINS.join(", ")} (rpm)
"intensity": one of ${INTENSITIES.join(", ")}
"prewash": true or false
"extraRinse": true or false
Example: {"program":"cotton","temperature":40,"spin":1000,"intensity":"normal","prewash":false,"extraRinse":false}`;

export type ParseResult =
  | { ok: true; data: Record<string, unknown>; json: string }
  | { ok: false; error: string };

/** Extract the first balanced JSON object from a model response. */
export function parseModelOutput(raw: string): ParseResult {
  const text = raw.trim();
  if (!text) return { ok: false, error: "The model returned an empty response." };
  for (let start = text.indexOf("{"); start !== -1; start = text.indexOf("{", start + 1)) {
    let depth = 0;
    let inStr = false;
    for (let i = start; i < text.length; i++) {
      const c = text[i];
      if (inStr) {
        if (c === "\\") i++;
        else if (c === '"') inStr = false;
        continue;
      }
      if (c === '"') inStr = true;
      else if (c === "{") depth++;
      else if (c === "}" && --depth === 0) {
        const candidate = text.slice(start, i + 1);
        try {
          const data = JSON.parse(candidate);
          if (data && typeof data === "object" && !Array.isArray(data))
            return { ok: true, data, json: candidate };
        } catch {
          /* try next */
        }
        break;
      }
    }
  }
  // Fallback: key=value / key: value pairs
  const kv: Record<string, unknown> = {};
  const re = /\b(program|temperature|temp|spin|intensity|prewash|pre-wash|extraRinse|extra_rinse)\s*[:=]\s*"?([\w.-]+)"?/gi;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text))) kv[m[1]!] = m[2];
  if (Object.keys(kv).length) return { ok: true, data: kv, json: JSON.stringify(kv) };
  return { ok: false, error: "No JSON object or key-value settings found in the model output." };
}

/** Constraints the user stated explicitly in natural language. */
export interface UserConstraints {
  program?: Program;
  temperature?: number;
  spin?: number;
  intensity?: Intensity;
  prewash?: boolean;
  extraRinse?: boolean;
}

const NEG = /(no|not|don'?t|do not|without|skip|disable|never|avoid)\b[\w\s,-]{0,20}?/;

function negated(text: string, term: RegExp): boolean | undefined {
  const neg = new RegExp(`${NEG.source}${term.source}`, "i");
  if (neg.test(text)) return false;
  if (new RegExp(term.source, "i").test(text)) return true;
  return undefined;
}

export function extractConstraints(prompt: string): UserConstraints {
  const t = prompt.toLowerCase();
  const c: UserConstraints = {};
  const temp = t.match(/(\d{1,2})\s*(°|º|degrees?|deg)?\s*c\b|(\d{1,2})\s*(°|º|degrees?)/);
  if (temp) c.temperature = Number(temp[1] ?? temp[3]);
  else if (/\bcold\b/.test(t)) c.temperature = 0;
  const spin = t.match(/(\d{3,4})\s*(rpm|spin)/);
  if (spin) c.spin = Number(spin[1]);
  else if (/\bno spin\b|\bwithout spin/.test(t)) c.spin = 0;
  const pre = negated(t, /pre[\s-]?wash/);
  if (pre !== undefined) c.prewash = pre;
  const rinse = negated(t, /extra[\s-]?rinse/);
  if (rinse !== undefined) c.extraRinse = rinse;
  if (/\bgentle|\bdelicate cycle|\bsoft cycle/.test(t)) c.intensity = "gentle";
  else if (/\bintensive|\bheavy[\s-]duty|\bheavily soiled/.test(t)) c.intensity = "intensive";
  const fabric: [RegExp, Program][] = [
    [/\bwool|\bcashmere/, "wool"],
    [/\bsilk|\bdelicates?\b|\blace|\blingerie/, "delicates"],
    [/\bsynthetic|\bpolyester|\bnylon/, "synthetics"],
    [/\bcotton|\btowels?|\bbed ?sheets?|\blinen/, "cotton"],
    [/\bquick|\bexpress|\bfast wash/, "quick"],
    [/\beco\b|\benergy[\s-]saving/, "eco"],
    [/\bmixed/, "mixed"],
  ];
  for (const [re, p] of fabric) if (re.test(t)) { c.program = p; break; }
  return c;
}

export type FieldSource = "model" | "corrected" | "default";

export interface ValidationIssue {
  field: keyof WasherSettings;
  severity: "correction" | "warning";
  message: string;
}

export interface ValidationResult {
  settings: WasherSettings;
  sources: Record<keyof WasherSettings, FieldSource>;
  issues: ValidationIssue[];
  constraints: UserConstraints;
}

const nearest = (v: number, list: readonly number[]) =>
  list.reduce((a, b) => (Math.abs(b - v) < Math.abs(a - v) ? b : a));

function toBool(v: unknown): boolean | undefined {
  if (typeof v === "boolean") return v;
  if (typeof v === "number") return v !== 0;
  if (typeof v === "string") {
    const s = v.toLowerCase();
    if (["true", "yes", "on", "1", "enabled"].includes(s)) return true;
    if (["false", "no", "off", "0", "disabled", "none"].includes(s)) return false;
  }
  return undefined;
}
function toNum(v: unknown): number | undefined {
  const n = typeof v === "number" ? v : typeof v === "string" ? parseFloat(v) : NaN;
  return Number.isFinite(n) ? n : undefined;
}

/** Validate parsed model output against the appliance schema and explicit user constraints. */
export function validateSettings(data: Record<string, unknown>, prompt: string): ValidationResult {
  const constraints = extractConstraints(prompt);
  const issues: ValidationIssue[] = [];
  const s: WasherSettings = { ...DEFAULT_SETTINGS };
  const src = Object.fromEntries(Object.keys(DEFAULT_SETTINGS).map((k) => [k, "default"])) as Record<
    keyof WasherSettings,
    FieldSource
  >;
  const get = (...keys: string[]) => {
    for (const k of Object.keys(data)) if (keys.includes(k.toLowerCase())) return data[k];
    return undefined;
  };

  // --- schema conformance ---
  const prog = get("program", "cycle", "mode");
  if (typeof prog === "string" && (PROGRAMS as readonly string[]).includes(prog.toLowerCase())) {
    s.program = prog.toLowerCase() as Program; src.program = "model";
  } else if (prog !== undefined) issues.push({ field: "program", severity: "warning", message: `Unsupported program "${String(prog)}" ignored.` });

  const temp = toNum(get("temperature", "temp"));
  if (temp !== undefined) {
    const n = nearest(temp, TEMPERATURES);
    s.temperature = n; src.temperature = "model";
    if (n !== temp) { src.temperature = "corrected"; issues.push({ field: "temperature", severity: "correction", message: `${temp}°C is not available; snapped to ${n}°C.` }); }
  }
  const spin = toNum(get("spin", "rpm", "spin_speed"));
  if (spin !== undefined) {
    const n = nearest(spin, SPINS);
    s.spin = n; src.spin = "model";
    if (n !== spin) { src.spin = "corrected"; issues.push({ field: "spin", severity: "correction", message: `${spin} rpm is not available; snapped to ${n} rpm.` }); }
  }
  const inten = get("intensity", "cycle_intensity");
  if (typeof inten === "string" && (INTENSITIES as readonly string[]).includes(inten.toLowerCase())) {
    s.intensity = inten.toLowerCase() as Intensity; src.intensity = "model";
  } else if (inten !== undefined) issues.push({ field: "intensity", severity: "warning", message: `Unsupported intensity "${String(inten)}" ignored.` });
  const pre = toBool(get("prewash", "pre-wash", "pre_wash"));
  if (pre !== undefined) { s.prewash = pre; src.prewash = "model"; }
  const rinse = toBool(get("extrarinse", "extra_rinse", "extra-rinse"));
  if (rinse !== undefined) { s.extraRinse = rinse; src.extraRinse = "model"; }

  // --- explicit user constraints override the model ---
  (Object.keys(constraints) as (keyof UserConstraints)[]).forEach((k) => {
    const want = constraints[k]!;
    if (k === "temperature" || k === "spin") {
      const list = k === "temperature" ? TEMPERATURES : SPINS;
      const n = nearest(want as number, list);
      if (s[k] !== n) {
        issues.push({ field: k, severity: "correction", message: src[k] === "default" ? `Model omitted ${k}; set to requested ${n}.` : `Model chose ${s[k]}, but you asked for ${want}; set to ${n}.` });
        s[k] = n; src[k] = "corrected";
      }
    } else if (s[k] !== want) {
      issues.push({ field: k, severity: "correction", message: src[k] === "default" ? `Model omitted ${k}; set to requested ${String(want)}.` : `Model set ${k} to ${String(s[k])}, but your request implies ${String(want)}.` });
      (s as unknown as Record<string, unknown>)[k] = want; src[k] = "corrected";
    }
  });

  // --- appliance capability limits ---
  const lim = PROGRAM_LIMITS[s.program];
  if (s.temperature > lim.maxTemp) {
    issues.push({ field: "temperature", severity: "correction", message: `${s.program} supports up to ${lim.maxTemp}°C; lowered from ${s.temperature}°C.` });
    s.temperature = lim.maxTemp; src.temperature = "corrected";
  }
  if (s.spin > lim.maxSpin) {
    issues.push({ field: "spin", severity: "correction", message: `${s.program} supports up to ${lim.maxSpin} rpm; lowered from ${s.spin}.` });
    s.spin = lim.maxSpin; src.spin = "corrected";
  }
  return { settings: s, sources: src, issues, constraints };
}
