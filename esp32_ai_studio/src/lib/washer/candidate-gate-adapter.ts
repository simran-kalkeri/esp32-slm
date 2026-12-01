import { FirmwareExecutionGate, GateAction, GateStatus, type GateDecision } from "./gate";
import { findClauseStart } from "./rules";

const GATE_PROGRAM_PATTERNS: [string, RegExp][] = [
  ["QUICK", /\b(?:quick\s+wash|quick\s+cycle|quickcycle)\b/gi],
  ["GENTLE", /\b(?:gentle\s+wash|gentle\s+cycle|wash\s+gently|wash\s+(?:(?:the|these)\s+)?(?:delicate\s+)?(?:clothes|load|items)\s+gently|wash\s+(?:them|it)\s+gently)\b/gi],
  ["HEAVY", /\b(?:heavy\s+duty|heavy\s+wash|heavy\s+cycle)\b/gi],
  ["NORMAL", /\b(?:normal\s+wash|normal\s+cycle)\b/gi],
  ["DELICATE", /\b(?:delicate\s+cycle|delicate\s+wash)\b/gi],
  ["WOOL", /\b(?:wool\s+cycle|woollen\s+cycle)\b/gi],
  ["COTTON", /\b(?:cotton\s+cycle|cotton\s+wash)\b/gi],
  ["DRUM_CLEAN", /\b(?:drum\s+clean|tub\s+clean)\b/gi],
  ["DRAIN", /\b(?:drain\s+water|drain\s+cycle)\b/gi],
  ["DRY", /\b(?:dry\s+cycle|dry\s+only)\b/gi],
  ["JEANS", /\b(?:jeans\s+wash|jeans\s+cycle|denim\s+wash|denim\s+cycle)\b/gi],
  ["MIXED", /\b(?:mixed\s+wash|mixed\s+cycle|mixed\s+fabrics?)\b/gi],
  ["RINSE", /\b(?:rinse\s+only|rinse\s+cycle)\b/gi],
  ["SPIN", /\b(?:spin\s+only|spin\s+cycle)\b/gi],
  ["SYNTHETIC", /\b(?:synthetic\s+wash|synthetic\s+cycle|synthetics?\s+cycle)\b/gi],
];
const PROGRAM_NEGATION = /\b(?:no|not|don't|do not|doesn't|does not|never|avoid|avoiding|without|skip|cancel|stop)\b/i;
const PROGRAM_CORRECTION = /\b(?:wait\s+no|actually\s+(?:do|run|use)|instead\s+(?:do|run|use))\b/i;

// ── Safety policy additions (2026-12-01); mirrors execution_adapter.py and execution_safety_gate.cpp ──
const CONTROL_INTENTS = ["STOP", "PAUSE", "CANCEL"];
const MOTOR_INTENTS = ["START_CYCLE", "RESUME"];
const SCALAR_FIELDS = [
  "intent", "program_concept", "program_source", "load_type", "load_type_source",
  "soil_level", "soil_level_source", "stain_type", "stain_type_source", "temperature",
  "temperature_source", "temperature_constraint", "spin_speed", "spin_speed_source",
  "spin_speed_constraint", "water_level", "water_level_source", "wash_duration",
  "wash_duration_source", "soak", "soak_source", "soak_duration", "rinse_count",
  "dry", "dry_source", "dry_duration",
];
const controlReason = (intent: string) =>
  intent === "STOP"
    ? "Dedicated stop intent 'STOP' processed safely; cycle stopped with motor and heating interlocked."
    : intent === "PAUSE"
      ? "Dedicated pause intent 'PAUSE' processed safely; cycle paused with motor and heating interlocked."
      : "Dedicated cancel intent 'CANCEL' processed safely; cycle cancelled with motor and heating interlocked.";
const controlAction = (intent: string) =>
  intent === "STOP" ? GateAction.STOP_CYCLE : intent === "PAUSE" ? GateAction.PAUSE_CYCLE : GateAction.CANCEL_CYCLE;
const CONTROL_PRIORITY_REASON = "Control-command priority: other requested settings were not applied.";
const STOP_WORD = /(?:^|[^A-Za-z0-9_-])(stop|cancel|pause|abort|halt)\b/gi;
const STOP_NEGATION = /\b(?:not|never|no|don't|do\s+not|without)\s+$/i;
const STOP_NEGATION_WINDOW = 30;
const DRY_MENTION = /\b(?:dry|dryer|drying|tumble)\b/i;
const RINSE_MENTION = /\b(?:rinse|rinses|rinsing)\b/i;
const DURATION_MENTION = /\b\d+\s*(?:mins?|minutes?|secs?|seconds?|hours?|hrs?)\b/i;

const isPresent = (value: unknown) => value !== null && value !== undefined && value !== "";

/** Returns the first unnegated stop/cancel/pause/abort/halt word (upper-case), else null. */
export function findExplicitStopWord(text: string): string | null {
  STOP_WORD.lastIndex = 0;
  for (const match of text.matchAll(STOP_WORD)) {
    const word = match[1];
    if (!word) continue;
    const pos = (match.index ?? 0) + match[0].length - word.length;
    const window = text.slice(Math.max(0, pos - STOP_NEGATION_WINDOW), pos);
    if (!STOP_NEGATION.test(window)) return word.toUpperCase();
  }
  return null;
}

/** Safety-priority pre-check evaluated before every other gate stage. */
export function controlCommandPrecheck(text: string, predictions: Record<string, unknown>): GateDecision | null {
  const cleaned = text.trim();
  if (!cleaned) return null;
  const intent = String(predictions["intent"] ?? "");
  if (CONTROL_INTENTS.includes(intent)) {
    const suppressed: Record<string, unknown> = {};
    for (const name of SCALAR_FIELDS.slice(1)) if (isPresent(predictions[name])) suppressed[name] = predictions[name];
    const reasons = [controlReason(intent)];
    if (Object.keys(suppressed).length) reasons.push(CONTROL_PRIORITY_REASON);
    return {
      status: GateStatus.ACCEPTED,
      action: controlAction(intent),
      can_actuate_motor: false,
      can_heat_water: false,
      dispatched_payload: { intent },
      suppressed_fields: suppressed,
      unresolved_constraints: [],
      reasons,
    };
  }
  if (MOTOR_INTENTS.includes(intent)) {
    const word = findExplicitStopWord(cleaned);
    if (word) {
      return {
        status: GateStatus.HELD_FOR_CLARIFICATION,
        action: GateAction.REQUEST_CLARIFICATION,
        can_actuate_motor: false,
        can_heat_water: false,
        dispatched_payload: { intent },
        suppressed_fields: {},
        unresolved_constraints: [`conflicting_control_command:${word}`],
        reasons: [`Intent '${intent}' conflicts with explicit '${word}' command in utterance; held for clarification with motor/heater interlocked.`],
      };
    }
  }
  return null;
}

/** Mirrors the production Python Washer3D6GateAdapter around the deterministic gate. */
export class CandidateGateAdapter {
  constructor(private readonly gate = new FirmwareExecutionGate()) {}

  serializeToFrame(...args: Parameters<FirmwareExecutionGate["serializeToFrame"]>) {
    return this.gate.serializeToFrame(...args);
  }

  serializeToCompactWokwi(...args: Parameters<FirmwareExecutionGate["serializeToCompactWokwi"]>) {
    return this.gate.serializeToCompactWokwi(...args);
  }

  validateAndGate(text: string, predictions: Record<string, unknown>): GateDecision {
    const originalIntent = predictions.intent;
    const cleaned = text.trim();
    const priority = controlCommandPrecheck(text, predictions);
    if (priority) return priority;
    const incomingUnresolved = (predictions.unresolved_constraints as string[] | undefined) ?? [];
    const incomingContradictions = incomingUnresolved.filter((value) => value.includes("contradictory") || value.includes("conflicting"));
    if (incomingContradictions.length) {
      return {
        status: GateStatus.HELD_FOR_CLARIFICATION,
        action: GateAction.REQUEST_CLARIFICATION,
        can_actuate_motor: false,
        can_heat_water: false,
        dispatched_payload: { intent: originalIntent },
        suppressed_fields: { unresolved_constraints: incomingUnresolved },
        unresolved_constraints: incomingUnresolved,
        reasons: [`Candidate Pre-Gate Intercept: Unresolved contradiction detected (${incomingContradictions.join(", ")}); held for user clarification with motor/heater interlocked.`],
      };
    }
    const detected: string[] = [];
    for (const [program, regex] of GATE_PROGRAM_PATTERNS) {
      regex.lastIndex = 0;
      for (const match of cleaned.matchAll(regex)) {
        const start = match.index ?? 0;
        const cStart = findClauseStart(cleaned, start);
        if (!PROGRAM_NEGATION.test(cleaned.slice(cStart, start).slice(-45)) && !detected.includes(program)) {
          detected.push(program);
          break;
        }
      }
    }
    if (detected.length > 1 && !PROGRAM_CORRECTION.test(cleaned)) {
      const joined = detected.join("/");
      return {
        status: GateStatus.HELD_FOR_CLARIFICATION,
        action: GateAction.REQUEST_CLARIFICATION,
        can_actuate_motor: false,
        can_heat_water: false,
        dispatched_payload: { intent: originalIntent },
        suppressed_fields: { detected_programs: detected },
        unresolved_constraints: [`conflicting_programs:${joined}`],
        reasons: [`Conflicting program concepts detected (${detected.join(", ")}) without resolution; held for user clarification.`],
      };
    }
    const disabled = (predictions.disabled_options as string[] | undefined) ?? [];
    const enabled = (predictions.options as string[] | undefined) ?? [];
    const adapted = { ...predictions };
    if (originalIntent === "DISABLE_OPTION" && disabled.length > 0) adapted.intent = "SET_PARAMETER";
    const dryRinse = originalIntent === "SET_DRY" || originalIntent === "SET_RINSE";
    if (dryRinse) adapted.intent = "SET_PARAMETER";

    const decision = this.gate.validateAndGate(text, adapted);
    if (decision.reasons.some((reason) => reason.startsWith("Candidate Pre-Gate Intercept:"))) return decision;
    decision.dispatched_payload.intent = originalIntent;
    if (disabled.length) decision.dispatched_payload.disabled_options = [...disabled];
    if (enabled.length) decision.dispatched_payload.options = [...enabled];
    else delete decision.dispatched_payload.options;

    // Dry/rinse values are dispatched only when grounded in the utterance (safety fix 2026-12-01).
    const hasDry = DRY_MENTION.test(cleaned);
    const hasRinse = RINSE_MENTION.test(cleaned);
    const hasDuration = DURATION_MENTION.test(cleaned);
    const dryRinseGrounding: [string, boolean][] = [
      ["rinse_count", hasRinse],
      ["dry", hasDry],
      ["dry_source", hasDry || predictions["dry_source"] !== "USER"],
      ["dry_duration", hasDry && hasDuration],
    ];
    for (const [field, grounded] of dryRinseGrounding) {
      if (predictions[field] === undefined || predictions[field] === null) continue;
      if (grounded) decision.dispatched_payload[field] = predictions[field];
      else decision.suppressed_fields[field] = predictions[field];
    }
    for (const field of ["load_type", "soil_level", "stain_type"] as const) {
      if (predictions[field] != null && !(field in decision.suppressed_fields)) decision.dispatched_payload[field] = predictions[field];
      const source = predictions[`${field}_source`];
      if (source != null) decision.dispatched_payload[`${field}_source`] = source;
    }
    for (const source of ["program_source", "temperature_source", "spin_speed_source", "water_level_source", "wash_duration_source", "soak_source"] as const) {
      if (predictions[source] != null && !(source in decision.suppressed_fields)) {
        decision.dispatched_payload[source] = predictions[source];
      }
    }

    if (originalIntent === "DISABLE_OPTION" && disabled.length && decision.status === GateStatus.ACCEPTED) {
      decision.reasons = [`Negative option intent 'DISABLE_OPTION' for ${JSON.stringify(disabled).replaceAll('"', "'")} accepted for controller state update; motor actuation interlocked.`];
    } else if (dryRinse && decision.status === GateStatus.ACCEPTED) {
      decision.reasons = [`Parameter setting intent '${String(originalIntent)}' accepted for controller state update; motor actuation interlocked.`];
    }

    if (decision.can_actuate_motor && (decision.action !== GateAction.EXECUTE_CYCLE || decision.status !== GateStatus.ACCEPTED)) {
      decision.can_actuate_motor = false;
      decision.reasons.push("Safety invariant: can_actuate_motor forced False on non-EXECUTE_CYCLE action.");
    }
    if (decision.can_actuate_motor && !["START_CYCLE", "RESUME"].includes(String(decision.dispatched_payload.intent))) {
      decision.can_actuate_motor = false;
      decision.reasons.push(`Safety invariant: can_actuate_motor forced False for intent ${String(originalIntent)}.`);
    }
    if (decision.can_actuate_motor && decision.unresolved_constraints.length) {
      decision.can_actuate_motor = false;
      decision.can_heat_water = false;
      decision.action = GateAction.REQUEST_CLARIFICATION;
      decision.status = GateStatus.HELD_FOR_CLARIFICATION;
      decision.reasons.push("Safety invariant: motor interlocked due to unresolved constraints.");
    }
    if (!decision.can_actuate_motor && decision.action !== GateAction.EXECUTE_CYCLE) decision.can_heat_water = false;
    return decision;
  }
}
