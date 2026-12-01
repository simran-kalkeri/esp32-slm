// Clause-aware heuristic rule processor for washing-machine SLM.
// Strictly ports ClauseAwareRuleProcessor (inference_exp3d_6.py) and program_rules_candidate_exp4b_3.json.

import { normScalar } from "./vocab";

export const NEGATION_PATTERN =
  "\\b(?:no|not|don't|do not|doesn't|does not|never|avoid|skip|without|don't use|do not use)\\b";
export const CEILING_PATTERN =
  "\\b(?:don't|do not|never)\\s+(?:let\\s+(?:the\\s+)?(?:wash\\s+)?temp(?:erature)?\\s+)?(?:go\\s+above|exceed)\\b";

const NEGATION_RE = new RegExp(NEGATION_PATTERN, "i");
const CEILING_RE = new RegExp(
  `(?:${CEILING_PATTERN})\\s+(\\d+)\\s*(?:°\\s*c|°|c|degrees?(?:\\s*celsius)?)?\\b`,
  "i",
);

export function findClauseStart(text: string, pos: number): number {
  const prefix = text.slice(0, pos);
  const boundaryIndices: number[] = [0];

  const punctRe = /[;.!?]|--/g;
  let m: RegExpExecArray | null;
  while ((m = punctRe.exec(prefix)) !== null) {
    boundaryIndices.push(m.index + m[0].length);
  }

  const conjRe = /\b(?:but|however|instead|rather|actually|wait\s+no)\b/gi;
  while ((m = conjRe.exec(prefix)) !== null) {
    boundaryIndices.push(m.index);
  }

  const commaClauseRe =
    /,\s*(?:(?:not|never|no|without)\b|(?:please\s+)?(?:use|set|change|make|wash|run|start|choose|select)\b)/gi;
  while ((m = commaClauseRe.exec(prefix)) !== null) {
    boundaryIndices.push(m.index + 1);
  }

  const verbRe =
    /\b(?:water|wash|cycle|clean|load|clothes|c|degrees|mins|minutes)\s+(?=(?:use|set|make|start|run|choose|select)\b)/gi;
  while ((m = verbRe.exec(prefix)) !== null) {
    boundaryIndices.push(m.index + m[0].length);
  }

  const valid = boundaryIndices.filter((b) => b <= pos);
  return valid.length > 0 ? Math.max(...valid) : 0;
}

export interface RuleTrace {
  matched: boolean;
  applied: boolean;
  program_rule: {
    matched: boolean;
    applied: boolean;
    matched_text?: string | null;
    pattern?: string | null;
    target_label?: string | null;
    effect?: string | null;
  };
  temperature_rule: {
    negation_detected: boolean;
    applied: boolean;
    action: string;
    prohibitions?: string[];
    effective_temp?: unknown;
    effective_constraint?: unknown;
    reason?: string;
  };
}

export const PROGRAM_RULES_SPECS: [string, string[]][] = [
  [
    "DRUM_CLEAN",
    [
      "\\bdrum[\\s-]*clean(?:ing)?\\b",
      "\\btub[\\s-]*clean(?:ing)?\\b"
    ]
  ],
  [
    "DRAIN",
    [
      "\\bdrain[\\s-]+only\\b",
      "\\bdrain[\\s-]+cycle\\b",
      "\\bdrain[\\s-]+program\\b",
      "\\bempty(?:ing)?\\s+the\\s+water\\b"
    ]
  ],
  [
    "DRY",
    [
      "\\bspin[\\s-]*dry\\b",
      "\\bdrying\\s+program\\b",
      "\\bdry(?:ing)?\\s+cycle\\b",
      "\\bdry\\s+program\\b"
    ]
  ],
  [
    "QUICK",
    [
      "\\bfast\\s+wash\\b",
      "\\bquick\\s+wash\\b",
      "\\bexpress\\s+cycle\\b",
      "\\bexpress\\s+wash\\b",
      "\\bswift\\s+wash\\b",
      "\\bshort\\s+cycle\\b",
      "\\bquick[\\s-]+cycle\\b",
      "\\bquickcycle\\b"
    ]
  ],
  [
    "NORMAL",
    [
      "\\bregular\\s+cycle\\b",
      "\\bregular\\s+wash\\b",
      "\\bstandard\\s+program\\b",
      "\\bnormal\\s+wash\\b",
      "\\bdaily\\s+wash\\b"
    ]
  ],
  [
    "GENTLE",
    [
      "\\bgentle[\\s-]+wash\\b",
      "\\bgentle[\\s-]+cycle\\b",
      "\\bwash[\\s-]+gently\\b",
      "\\bwash\\s+(?:(?:the|these)\\s+)?(?:delicate\\s+)?(?:clothes|load|items)\\s+gently\\b",
      "\\bwash\\s+(?:them|it)\\s+gently\\b",
      "\\bgently[\\s-]+wash(?:ing)?\\b"
    ]
  ],
  [
    "HEAVY",
    [
      "\\bheavy[\\s-]+duty[\\s-]+wash\\b",
      "\\bheavy[\\s-]+duty[\\s-]+cycle\\b",
      "\\bheavy[\\s-]+wash\\b",
      "\\bheavy[\\s-]+cycle\\b"
    ]
  ]
];

const COMPILED_PROGRAM_RULES: [string, RegExp[]][] = PROGRAM_RULES_SPECS.map(([label, patterns]) => [
  label,
  patterns.map((p) => new RegExp(p, "i")),
]);

const TEMP_KEYWORD_SPECS: [string, string | null, RegExp][] = [
  ["COLD", "NOT_COLD", /\bcold(?:[\s-]+water)?\b/i],
  ["HOT", "NOT_HOT", /\bhot(?:[\s-]+water)?\b/i],
  ["WARM", null, /\bwarm(?:[\s-]+water)?\b/i],
];

const TEMP_NUM_PATTERN = /\b(20|30|40|60)\s*(?:°\s*C|°|C|degrees?(?:\s*celsius)?)\b/gi;

export function evaluateProgramRules(text: string): {
  matched: boolean;
  label: string | null;
  normalized_label: string | null;
  matched_text: string | null;
  pattern: string | null;
} {
  const candidates: {
    start: number;
    negLen: number;
    label: string;
    matchedText: string;
    pattern: string;
  }[] = [];

  for (const [label, patterns] of COMPILED_PROGRAM_RULES) {
    for (const pattern of patterns) {
      const p = new RegExp(pattern.source, "gi");
      let m: RegExpExecArray | null;
      while ((m = p.exec(text)) !== null) {
        const matchStart = m.index;
        const cStart = findClauseStart(text, matchStart);
        const clausePrefix = text.slice(cStart, matchStart);
        const recentWindow = clausePrefix.slice(-45);
        if (!NEGATION_RE.test(recentWindow)) {
          candidates.push({
            start: matchStart,
            negLen: -m[0].length,
            label,
            matchedText: m[0],
            pattern: pattern.source,
          });
        }
      }
    }
  }

  if (candidates.length === 0) {
    return { matched: false, label: null, normalized_label: null, matched_text: null, pattern: null };
  }

  candidates.sort((a, b) => a.start - b.start || a.negLen - b.negLen);
  const best = candidates[0]!;
  const normLabel = String(normScalar(best.label) ?? best.label);
  return {
    matched: true,
    label: best.label,
    normalized_label: normLabel,
    matched_text: best.matchedText,
    pattern: best.pattern,
  };
}

export function evaluateTemperatureRules(
  text: string,
  rawPredictions: Record<string, unknown>,
): {
  applied: boolean;
  negation_detected: boolean;
  temperature: unknown;
  temperature_source: unknown;
  temperature_constraint: unknown;
  rule_trace: RuleTrace["temperature_rule"];
} {
  const textClean = text.trim();
  const prohibitions: {
    target: string | number;
    constraint: string | null;
    start: number;
    end: number;
    matchedText: string;
  }[] = [];

  // A. Ceiling prohibitions
  const ceilingMatch = CEILING_RE.exec(textClean);
  if (ceilingMatch) {
    prohibitions.push({
      target: "CEILING_HOT",
      constraint: "NOT_HOT",
      start: ceilingMatch.index,
      end: ceilingMatch.index + ceilingMatch[0].length,
      matchedText: ceilingMatch[0],
    });
  }

  // B. Qualitative keywords
  for (const [label, constraint, pattern] of TEMP_KEYWORD_SPECS) {
    const p = new RegExp(pattern.source, "gi");
    let m: RegExpExecArray | null;
    while ((m = p.exec(textClean)) !== null) {
      const matchStart = m.index;
      const cStart = findClauseStart(textClean, matchStart);
      const clausePrefix = textClean.slice(cStart, matchStart);
      const recentWindow = clausePrefix.slice(-45);
      if (NEGATION_RE.test(recentWindow)) {
        prohibitions.push({
          target: label,
          constraint,
          start: matchStart,
          end: matchStart + m[0].length,
          matchedText: m[0],
        });
      }
    }
  }

  // C. Directly negated numbers
  const numRe = new RegExp(TEMP_NUM_PATTERN.source, "gi");
  let numMatch: RegExpExecArray | null;
  while ((numMatch = numRe.exec(textClean)) !== null) {
    const matchStart = numMatch.index;
    if (ceilingMatch && matchStart >= ceilingMatch.index && matchStart < ceilingMatch.index + ceilingMatch[0].length) {
      continue;
    }
    const cStart = findClauseStart(textClean, matchStart);
    const clausePrefix = textClean.slice(cStart, matchStart);
    const recentWindow = clausePrefix.slice(-45);
    if (NEGATION_RE.test(recentWindow)) {
      prohibitions.push({
        target: parseInt(numMatch[1]!, 10),
        constraint: null,
        start: matchStart,
        end: matchStart + numMatch[0].length,
        matchedText: numMatch[0],
      });
    }
  }

  if (prohibitions.length === 0) {
    return {
      applied: false,
      negation_detected: false,
      temperature: rawPredictions["temperature"],
      temperature_source: rawPredictions["temperature_source"],
      temperature_constraint: rawPredictions["temperature_constraint"],
      rule_trace: {
        negation_detected: false,
        applied: false,
        action: "NONE",
        reason: "No temperature negation pattern detected.",
      },
    };
  }

  // Extract unnegated positive candidates
  const posCandidates: { start: number; value: number | string }[] = [];
  const posNumRe = new RegExp(TEMP_NUM_PATTERN.source, "gi");
  while ((numMatch = posNumRe.exec(textClean)) !== null) {
    const matchStart = numMatch.index;
    const inProhibition = prohibitions.some((p) => matchStart >= p.start && matchStart < p.end);
    if (inProhibition) continue;
    const cStart = findClauseStart(textClean, matchStart);
    const clausePrefix = textClean.slice(cStart, matchStart);
    const recentWindow = clausePrefix.slice(-45);
    if (!NEGATION_RE.test(recentWindow)) {
      posCandidates.push({ start: matchStart, value: parseInt(numMatch[1]!, 10) });
    }
  }

  for (const [label, , pattern] of [
    ["WARM", null, /\bwarm(?:[\s-]+water)?\b/i],
    ["COLD", null, /\bcold(?:[\s-]+water)?\b/i],
  ] as const) {
    if (prohibitions.some((p) => p.target === label)) continue;
    const p = new RegExp(pattern.source, "gi");
    let m: RegExpExecArray | null;
    while ((m = p.exec(textClean)) !== null) {
      const matchStart = m.index;
      const cStart = findClauseStart(textClean, matchStart);
      const clausePrefix = textClean.slice(cStart, matchStart);
      const recentWindow = clausePrefix.slice(-45);
      if (!NEGATION_RE.test(recentWindow)) {
        posCandidates.push({ start: matchStart, value: label });
      }
    }
  }

  posCandidates.sort((a, b) => a.start - b.start);
  const effectiveTemp = posCandidates.length > 0 ? posCandidates[0]!.value : null;
  const effectiveSource = effectiveTemp !== null ? "USER" : null;
  const primaryConstraint = prohibitions.length > 0 ? prohibitions[0]!.constraint : null;
  const pyRepr = (value: unknown) => value === null || value === undefined ? "None" : String(value);

  return {
    applied: true,
    negation_detected: true,
    temperature: effectiveTemp,
    temperature_source: effectiveSource,
    temperature_constraint: primaryConstraint,
    rule_trace: {
      negation_detected: true,
      applied: true,
      action: "APPLIED",
      prohibitions: prohibitions.map((p) => p.matchedText),
      effective_temp: effectiveTemp,
      effective_constraint: primaryConstraint,
      reason: `Prohibited ${prohibitions.length} temp mention(s); effective temp: ${pyRepr(effectiveTemp)}, constraint: ${pyRepr(primaryConstraint)}`,
    },
  };
}

export function applyRules(
  text: string,
  rawPredictions: Record<string, unknown>,
): { adjustedPredictions: Record<string, unknown>; ruleTrace: RuleTrace } {
  const adjusted = { ...rawPredictions };
  const textClean = text.trim();

  // 1. Program rules
  const progInfo = evaluateProgramRules(textClean);
  let progApplied = false;
  const rawProg = rawPredictions["program_concept"];

  if (progInfo.matched) {
    const targetProg = progInfo.normalized_label;
    if (targetProg !== rawProg) {
      adjusted["program_concept"] = targetProg;
      progApplied = true;
    }
  }

  // 2. Temperature rules
  const tempRes = evaluateTemperatureRules(textClean, rawPredictions);
  let tempApplied = false;
  if (tempRes.applied) {
    tempApplied = true;
    adjusted["temperature"] = tempRes.temperature;
    adjusted["temperature_source"] = tempRes.temperature_source;
    adjusted["temperature_constraint"] = tempRes.temperature_constraint;
  }

  const ruleTrace: RuleTrace = {
    matched: progInfo.matched || tempRes.negation_detected,
    applied: progApplied || tempApplied,
    program_rule: {
      matched: progInfo.matched,
      applied: progApplied,
      matched_text: progInfo.matched_text,
      pattern: progInfo.pattern,
      target_label: progInfo.normalized_label,
      effect: progApplied ? `'${rawProg === null || rawProg === undefined ? "None" : String(rawProg)}' -> '${progInfo.normalized_label}'` : "None",
    },
    temperature_rule: tempRes.rule_trace,
  };

  return { adjustedPredictions: adjusted, ruleTrace };
}
