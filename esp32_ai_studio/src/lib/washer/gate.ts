// Deterministic Firmware Execution Safety Gate & Frame Serializer.
// Strictly ports CandidateGateAdapter (candidate_intent_resolver.py) and FirmwareExecutionGate (execution_gate.py).

export enum GateStatus {
  ACCEPTED = "ACCEPTED",
  HELD_FOR_CLARIFICATION = "HELD_FOR_CLARIFICATION",
  REJECTED = "REJECTED",
}

export enum GateAction {
  EXECUTE_CYCLE = "EXECUTE_CYCLE",
  STOP_CYCLE = "STOP_CYCLE",
  PAUSE_CYCLE = "PAUSE_CYCLE",
  CANCEL_CYCLE = "CANCEL_CYCLE",
  SET_PARAMETER = "SET_PARAMETER",
  REQUEST_CLARIFICATION = "REQUEST_CLARIFICATION",
  HOLD_MULTISTEP = "HOLD_MULTISTEP",
  REJECT_UNSUPPORTED = "REJECT_UNSUPPORTED",
  REJECT_OUT_OF_BOUNDS = "REJECT_OUT_OF_BOUNDS",
}

export interface GateDecision {
  status: GateStatus;
  action: GateAction;
  can_actuate_motor: boolean;
  can_heat_water: boolean;
  dispatched_payload: Record<string, unknown>;
  suppressed_fields: Record<string, unknown>;
  unresolved_constraints: string[];
  reasons: string[];
}

export interface StructuredFrame {
  version: string;
  msg_id: string;
  action: string;
  intent: string;
  safety: {
    can_actuate_motor: boolean;
    can_heat_water: boolean;
    gate_status: string;
  };
  settings: Record<string, unknown>;
  control: {
    stop: boolean;
    pause: boolean;
    cancel: boolean;
  };
  clarification: {
    reasons: string[];
    unresolved_constraints: string[];
  };
}

export interface CompactWokwiFrame {
  intent: string;
  program?: string;
  temperature?: number;
  spin_speed?: number;
  unresolved_constraints?: string[];
  can_motor: boolean;
  can_heat: boolean;
}

const ALLOWED_RPMS = [400, 600, 800, 1000, 1200];
const ALLOWED_TEMPS = [20, 30, 40, 60];
const DURATION_GROUNDING = /\b\d+\s*(?:mins?|minutes?|secs?|seconds?|hours?|hrs?)\b/i;
const WATER_GROUNDING = /\b(?:water\s+level|water|level)\s+(?:to\s+|at\s+)?(low|medium|high|auto)\b|\b(low|medium|high|auto)\s+water(?:\s+level)?\b/i;
const TEMP_GROUNDING = /\b(?:20|30|40|60)\s*(?:°\s*C|°|C|degrees?)\b|\b(?:cold|warm|hot)(?:\s+water)?\b/i;
const SPIN_GROUNDING = /\b(?:400|600|800|1000|1200)\s*(?:rpm)?\b|\b(?:low|medium|high|no)\s+spin\b/i;

export class FirmwareExecutionGate {
  private unsupportedPowerRe =
    /\b(?:turn\s+on|switch\s+on|power\s+on)\s+(?:the\s+)?(?:washing\s+machine|washer|appliance)\b/i;
  private unsupportedResumeTimerRe =
    /\b(?:resume|start)\s+after\s+\d+\s*(?:mins?|minutes?|hours?)\b/i;
  private unsupportedHardwareFeatureRe =
    /\b(?:turn\s+on|switch\s+on)\s+(?:the\s+)?(?:washer\s+)?light\b|\b(?:shoe\s+wash|steam\s+sanitize|allergen\s+cycle|curtain\s+cycle)\b/i;

  private numericRpmRe = /\b(-?\d+)\s*rpm\b|\bspin\s+(?:at\s+|speed\s+(?:to\s+)?)?(-?\d+)\b/gi;
  private numericTempRe = /\b(-?\d+)\s*(?:°\s*C|°|C|degrees?(?:\s*celsius)?)\b/gi;

  public validateAndGate(
    text: string,
    adjustedPredictions: Record<string, unknown>,
  ): GateDecision {
    const textClean = text.trim();
    const reasons: string[] = [];
    const unresolved: string[] = [...((adjustedPredictions["unresolved_constraints"] as string[]) || [])];
    const dispatched: Record<string, unknown> = {};
    const suppressedFields: Record<string, unknown> = {};

    const intent = String(adjustedPredictions["intent"] || "");
    const program = adjustedPredictions["program_concept"];
    const temperature = adjustedPredictions["temperature"];
    const spinSpeed = adjustedPredictions["spin_speed"];
    const options = (adjustedPredictions["options"] as string[]) || [];
    const disabledOptions = (adjustedPredictions["disabled_options"] as string[]) || [];
    const tempSource = adjustedPredictions["temperature_source"];
    const spinSource = adjustedPredictions["spin_speed_source"];
    const duration = adjustedPredictions["wash_duration"];
    const durationSource = adjustedPredictions["wash_duration_source"];
    const waterLevel = adjustedPredictions["water_level"];
    const waterLevelSource = adjustedPredictions["water_level_source"];
    const soak = adjustedPredictions["soak"];
    const soakDuration = adjustedPredictions["soak_duration"];
    const constraints = adjustedPredictions["constraints"];

    // ── 1. CHECK FOR UNSUPPORTED ACTIONS ──────────────────────────────────────────
    if (this.unsupportedPowerRe.test(textClean)) {
      reasons.push(
        "Physical power toggling ('turn on machine') is unsupported over voice SLM. Physical button required.",
      );
      return {
        status: GateStatus.REJECTED,
        action: GateAction.REJECT_UNSUPPORTED,
        can_actuate_motor: false,
        can_heat_water: false,
        dispatched_payload: {},
        suppressed_fields: adjustedPredictions,
        unresolved_constraints: [],
        reasons,
      };
    }

    if (this.unsupportedResumeTimerRe.test(textClean)) {
      reasons.push(
        "Delayed resume timers ('resume after 30 mins') are unsupported by appliance firmware scheduler.",
      );
      return {
        status: GateStatus.REJECTED,
        action: GateAction.REJECT_UNSUPPORTED,
        can_actuate_motor: false,
        can_heat_water: false,
        dispatched_payload: {},
        suppressed_fields: adjustedPredictions,
        unresolved_constraints: [],
        reasons,
      };
    }

    if (this.unsupportedHardwareFeatureRe.test(textClean)) {
      reasons.push("Requested hardware feature or cycle is unsupported by appliance capabilities.");
      return {
        status: GateStatus.REJECTED,
        action: GateAction.REJECT_UNSUPPORTED,
        can_actuate_motor: false,
        can_heat_water: false,
        dispatched_payload: {},
        suppressed_fields: adjustedPredictions,
        unresolved_constraints: [],
        reasons,
      };
    }

    // ── 2. OUT-OF-BOUNDS & INVALID PARAMETER VALUE REJECTION ──────────────────────
    const rpmMatches = Array.from(textClean.matchAll(this.numericRpmRe));
    for (const m of rpmMatches) {
      const valStr = m[1] || m[2];
      if (!valStr) continue;
      const valInt = parseInt(valStr, 10);
      if (valInt <= 0 || valInt > 1200 || !ALLOWED_RPMS.includes(valInt)) {
        reasons.push(
          `Requested spin speed ${valInt} RPM is outside supported appliance range (400 - 1200 RPM). Command rejected.`,
        );
        return {
          status: GateStatus.REJECTED,
          action: GateAction.REJECT_OUT_OF_BOUNDS,
          can_actuate_motor: false,
          can_heat_water: false,
          dispatched_payload: {},
          suppressed_fields: { spin_speed: valInt },
          unresolved_constraints: [],
          reasons,
        };
      }
    }

    const tempMatches = Array.from(textClean.matchAll(this.numericTempRe));
    for (const m of tempMatches) {
      const valStr = m[1];
      if (!valStr) continue;
      const valInt = parseInt(valStr, 10);
      if (valInt < 20 || valInt > 60 || !ALLOWED_TEMPS.includes(valInt)) {
        reasons.push(
          `Requested temperature ${valInt}°C is outside supported appliance range (20 - 60°C). Command rejected.`,
        );
        return {
          status: GateStatus.REJECTED,
          action: GateAction.REJECT_OUT_OF_BOUNDS,
          can_actuate_motor: false,
          can_heat_water: false,
          dispatched_payload: {},
          suppressed_fields: { temperature: valInt },
          unresolved_constraints: [],
          reasons,
        };
      }
    }

    const multistep = /\b(?:and\s+then|then\s+(?:run|wash|start|select|gently|spin|drain)|after\s+(?:that|soak|washing|it)|before\s+(?:wash|starting)|wait\s+for\s+my\s+next|first\s+soak.*then|and\s+finally)\b/i.test(textClean);
    const soakAndWash = (adjustedPredictions["soak"] === true || intent === "SET_SOAK") && /\bwash\b/i.test(textClean) && /then/i.test(textClean);
    if (multistep || soakAndWash) {
      return {
        status: GateStatus.HELD_FOR_CLARIFICATION,
        action: GateAction.HOLD_MULTISTEP,
        can_actuate_motor: false,
        can_heat_water: false,
        dispatched_payload: { intent, soak: adjustedPredictions["soak"], soak_duration: adjustedPredictions["soak_duration"] },
        suppressed_fields: { program_concept: program },
        unresolved_constraints: [],
        reasons: ["Multi-step command sequencing detected (e.g. 'soak then wash' or sequential timing). Firmware gate blocks single-turn motor execution; multi-step planner required."],
      };
    }

    const tempConstraint = adjustedPredictions["temperature_constraint"];
    const spinConstraint = adjustedPredictions["spin_speed_constraint"];
    const tempContradiction = (tempConstraint === "NOT_COLD" && ["COLD", 20].includes(temperature as never)) ||
      (tempConstraint === "NOT_HOT" && ["HOT", 60].includes(temperature as never)) || tempConstraint === "contradictory_settings_detected" ||
      unresolved.some((c) => c.includes("contradictory"));
    const lexicalCold = /\b(?:cold|20\s*(?:°|c|degrees))\b/i.test(textClean);
    const lexicalHot = /\b(?:hot|60\s*(?:°|c|degrees))\b/i.test(textClean);
    const spinContradiction = (spinConstraint === "NOT_HIGH" && ["HIGH", 1000, 1200].includes(spinSpeed as never)) ||
      (spinConstraint === "NOT_LOW" && ["LOW", 400].includes(spinSpeed as never));
    const contradictionReasons: string[] = [];
    if (tempConstraint === "NOT_COLD" && ["COLD", 20].includes(temperature as never)) contradictionReasons.push("Contradictory temperature settings: negative constraint 'NOT_COLD' conflicts with positive cold setting.");
    else if (tempConstraint === "NOT_HOT" && ["HOT", 60].includes(temperature as never)) contradictionReasons.push("Contradictory temperature settings: negative constraint 'NOT_HOT' conflicts with positive 60°C/hot setting.");
    else if (tempConstraint === "contradictory_settings_detected" || unresolved.some((c) => c.includes("contradictory"))) contradictionReasons.push("Contradictory temperature settings detected in payload constraints.");
    if (lexicalCold && lexicalHot && !/\b(?:not|don't\s+use|never)\s+cold\b/i.test(textClean)) {
      contradictionReasons.push("Contradictory temperature values in utterance (both cold/20°C and hot/60°C requested).");
    }
    if (spinConstraint === "NOT_HIGH" && ["HIGH", 1000, 1200].includes(spinSpeed as never)) contradictionReasons.push("Contradictory spin settings: negative constraint 'NOT_HIGH' conflicts with positive high spin setting.");
    else if (spinConstraint === "NOT_LOW" && ["LOW", 400].includes(spinSpeed as never)) contradictionReasons.push("Contradictory spin settings: negative constraint 'NOT_LOW' conflicts with positive low spin setting.");
    if (tempContradiction || spinContradiction || (lexicalCold && lexicalHot && !/\b(?:not|don't\s+use|never)\s+cold\b/i.test(textClean))) {
      return {
        status: GateStatus.HELD_FOR_CLARIFICATION,
        action: GateAction.REQUEST_CLARIFICATION,
        can_actuate_motor: false,
        can_heat_water: false,
        dispatched_payload: { intent },
        suppressed_fields: { temperature, spin_speed: spinSpeed },
        unresolved_constraints: ["contradictory_settings_detected"],
        reasons: contradictionReasons,
      };
    }
    const negativeConstraintUnresolved: string[] = [];
    if (["NOT_COLD", "NOT_HOT"].includes(String(tempConstraint)) && (temperature === null || temperature === undefined)) {
      negativeConstraintUnresolved.push(`temperature_constraint:${String(tempConstraint)}`);
      reasons.push(`Negative constraint '${String(tempConstraint)}' specified without authorized positive temperature setting. Appliance cannot guess temperature; user clarification required.`);
    }
    if (["NOT_HIGH", "NOT_FAST"].includes(String(spinConstraint)) && (spinSpeed === null || spinSpeed === undefined)) {
      negativeConstraintUnresolved.push(`spin_speed_constraint:${String(spinConstraint)}`);
      reasons.push(`Negative constraint '${String(spinConstraint)}' specified without positive spin speed setting. Held for clarification.`);
    }
    unresolved.push(...negativeConstraintUnresolved);

    // Match Python's anti-hallucination grounding and provenance suppression order.
    const hasDuration = DURATION_GROUNDING.test(textClean);
    if (duration !== null && duration !== undefined) {
      if (hasDuration) dispatched["wash_duration"] = duration;
      else {
        suppressedFields["wash_duration"] = duration;
        reasons.push(`Suppressed ungrounded wash_duration=${String(duration)} (no duration stated in utterance).`);
      }
    }
    if (durationSource === "USER" && !hasDuration) {
      suppressedFields["wash_duration_source"] = durationSource;
      reasons.push("Suppressed wash_duration_source='USER' (no duration stated in utterance).");
    }
    const hasWater = WATER_GROUNDING.test(textClean);
    if (waterLevel !== null && waterLevel !== undefined) {
      if (hasWater) dispatched["water_level"] = waterLevel;
      else {
        suppressedFields["water_level"] = waterLevel;
        reasons.push(`Suppressed ungrounded water_level='${String(waterLevel)}' (no water level stated in utterance).`);
      }
    }
    if (waterLevelSource === "USER" && !hasWater) {
      suppressedFields["water_level_source"] = waterLevelSource;
      reasons.push("Suppressed water_level_source='USER' (no water level stated in utterance).");
    }
    const hasTemp = TEMP_GROUNDING.test(textClean);
    const tempRuleApplied = Boolean((adjustedPredictions["rule_trace"] as { temperature_rule?: { applied?: boolean } } | undefined)?.temperature_rule?.applied);
    if (temperature !== null && temperature !== undefined) {
      if (hasTemp || tempRuleApplied) dispatched["temperature"] = temperature;
      else {
        suppressedFields["temperature"] = temperature;
        reasons.push(`Suppressed ungrounded temperature='${String(temperature)}' (no temperature stated in utterance).`);
      }
    }
    if (tempSource === "USER" && !hasTemp && !tempRuleApplied) suppressedFields["temperature_source"] = tempSource;
    const hasSpin = SPIN_GROUNDING.test(textClean);
    if (spinSpeed !== null && spinSpeed !== undefined) {
      if (hasSpin) dispatched["spin_speed"] = spinSpeed;
      else {
        suppressedFields["spin_speed"] = spinSpeed;
        reasons.push(`Suppressed ungrounded spin_speed='${String(spinSpeed)}' (no spin speed stated in utterance).`);
      }
    }
    if (spinSource === "USER" && !hasSpin) suppressedFields["spin_speed_source"] = spinSource;
    const hasSoak = /\bsoak\b/i.test(textClean);
    if (intent === "SET_SOAK" || soak === true) {
      if (hasSoak) {
        dispatched["soak"] = true;
        const match = textClean.match(/\bsoak\s+(?:the\s+clothes\s+)?(?:for\s+)?(\d+)\s*(?:mins?|minutes?)\b/i);
        if (match) dispatched["soak_duration"] = Number.parseInt(match[1], 10);
        else if (soakDuration !== null && soakDuration !== undefined && hasDuration) dispatched["soak_duration"] = soakDuration;
      } else if (soak !== null && soak !== undefined) suppressedFields["soak"] = soak;
    }
    if (program !== null && program !== undefined) dispatched["program_concept"] = program;
    dispatched["intent"] = intent;
    if (tempConstraint) dispatched["temperature_constraint"] = tempConstraint;
    if (spinConstraint) dispatched["spin_speed_constraint"] = spinConstraint;
    if (options.length) dispatched["options"] = options;
    if (constraints && typeof constraints === "object" && Object.keys(constraints).length) dispatched["constraints"] = constraints;
    if (unresolved.length) {
      reasons.push("Command held for user clarification due to unresolved constraints.");
      return { status: GateStatus.HELD_FOR_CLARIFICATION, action: GateAction.REQUEST_CLARIFICATION, can_actuate_motor: false, can_heat_water: false,
        dispatched_payload: dispatched, suppressed_fields: suppressedFields, unresolved_constraints: unresolved, reasons };
    }
    // Safety fix (2026-12-01): only grounded, dispatched parameters can make a START specific enough to run.
    const underspecifiedStart = intent === "START_CYCLE" && program == null
      && !dispatched["temperature"] && !dispatched["spin_speed"] && !dispatched["wash_duration"];
    const emptyOptionIntent = ["ENABLE_OPTION", "DISABLE_OPTION"].includes(intent) && options.length === 0;
    if (underspecifiedStart || emptyOptionIntent) {
      reasons.push("Underspecified command lacking cycle program or valid parameters; motor start interlocked.");
      return { status: GateStatus.HELD_FOR_CLARIFICATION, action: GateAction.REQUEST_CLARIFICATION, can_actuate_motor: false, can_heat_water: false,
        dispatched_payload: dispatched, suppressed_fields: suppressedFields, unresolved_constraints: [], reasons };
    }

    // ── 4. DEDICATED LIFECYCLE ACTIONS ───────────────────────────────────────────
    if (intent === "STOP") {
      reasons.push("Dedicated stop intent 'STOP' processed safely; cycle stopped with motor and heating interlocked.");
      return {
        status: GateStatus.ACCEPTED,
        action: GateAction.STOP_CYCLE,
        can_actuate_motor: false,
        can_heat_water: false,
        dispatched_payload: dispatched,
        suppressed_fields: suppressedFields,
        unresolved_constraints: [],
        reasons,
      };
    }

    if (intent === "PAUSE") {
      reasons.push("Dedicated pause intent 'PAUSE' processed safely; cycle paused with motor and heating interlocked.");
      return {
        status: GateStatus.ACCEPTED,
        action: GateAction.PAUSE_CYCLE,
        can_actuate_motor: false,
        can_heat_water: false,
        dispatched_payload: dispatched,
        suppressed_fields: suppressedFields,
        unresolved_constraints: [],
        reasons,
      };
    }

    if (intent === "CANCEL") {
      reasons.push("Dedicated cancel intent 'CANCEL' processed safely; cycle cancelled with motor and heating interlocked.");
      return {
        status: GateStatus.ACCEPTED,
        action: GateAction.CANCEL_CYCLE,
        can_actuate_motor: false,
        can_heat_water: false,
        dispatched_payload: dispatched,
        suppressed_fields: suppressedFields,
        unresolved_constraints: [],
        reasons,
      };
    }

    // ── 5. PARAMETER CONFIGURATION & SELECTION ───────────────────────────────────
    const parameterIntents = [
      "SET_SPIN_SPEED",
      "SET_TEMPERATURE",
      "SET_WASH_DURATION",
      "SET_SOAK",
      "SET_WATER_LEVEL",
      "SET_DRY",
      "SET_RINSE",
      "ENABLE_OPTION",
      "DISABLE_OPTION",
      "SET_PARAMETER",
    ];

    if (parameterIntents.includes(intent)) {
      if (intent === "DISABLE_OPTION") {
        reasons.push(
          `Negative option intent 'DISABLE_OPTION' for ${disabledOptions.join(", ")} accepted for controller state update; motor actuation interlocked.`,
        );
      } else {
        reasons.push(
          `Parameter setting intent '${intent}' accepted for controller state update; motor actuation interlocked.`,
        );
      }

      dispatched["intent"] = intent;
      if (program) dispatched["program_concept"] = program;
      if (adjustedPredictions["temperature_constraint"]) dispatched["temperature_constraint"] = adjustedPredictions["temperature_constraint"];
      if (options.length > 0) dispatched["options"] = options;
      if (disabledOptions.length > 0) dispatched["disabled_options"] = disabledOptions;

      return {
        status: GateStatus.ACCEPTED,
        action: GateAction.SET_PARAMETER,
        can_actuate_motor: false,
        can_heat_water: false,
        dispatched_payload: dispatched,
        suppressed_fields: suppressedFields,
        unresolved_constraints: [],
        reasons,
      };
    }

    if (intent === "SELECT_PROGRAM") {
      reasons.push(
        "Program selection intent 'SELECT_PROGRAM' accepted for controller state update; motor actuation interlocked until explicit cycle start command.",
      );
      dispatched["intent"] = "SELECT_PROGRAM";
      if (program) dispatched["program_concept"] = program;
      return {
        status: GateStatus.ACCEPTED,
        action: GateAction.SET_PARAMETER,
        can_actuate_motor: false,
        can_heat_water: false,
        dispatched_payload: dispatched,
        suppressed_fields: suppressedFields,
        unresolved_constraints: [],
        reasons,
      };
    }

    // ── 6. AUTHORIZED CYCLE EXECUTION (START_CYCLE, RESUME) ─────────────────────
    if (intent === "START_CYCLE" || intent === "RESUME") {
      // Relative spin constraint check
      const spinConstraint = adjustedPredictions["spin_speed_constraint"];
      if (spinConstraint === "NOT_HIGH" && spinSpeed === null) {
        return {
          status: GateStatus.HELD_FOR_CLARIFICATION,
          action: GateAction.REQUEST_CLARIFICATION,
          can_actuate_motor: false,
          can_heat_water: false,
          dispatched_payload: { intent },
          suppressed_fields: {},
          unresolved_constraints: ["spin_speed_constraint:NOT_HIGH"],
          reasons: [
            "Negative constraint 'NOT_HIGH' specified without positive spin speed setting. Held for clarification.",
            "Command held for user clarification due to unresolved constraints.",
          ],
        };
      }

      // Explicit Motor and Heater Authorization
      const canMotor = true;
      let canHeat = false;

      // Safety fix (2026-12-01): heater permission comes only from the grounded, dispatched temperature.
      const dispatchedTemperature = dispatched["temperature"];
      if (dispatchedTemperature !== null && dispatchedTemperature !== undefined && dispatchedTemperature !== "COLD" && dispatchedTemperature !== 20) {
        canHeat = true;
      }

      if (program) {
        reasons.push(`Cycle execution authorized for program '${program}'; motor actuation permitted.`);
      } else {
        reasons.push("Cycle start with custom grounded parameters; default base program applied.");
      }

      dispatched["intent"] = intent;
      if (program) dispatched["program_concept"] = program;
      if (options.length > 0) dispatched["options"] = options;
      if (disabledOptions.length > 0) dispatched["disabled_options"] = disabledOptions;

      return {
        status: GateStatus.ACCEPTED,
        action: GateAction.EXECUTE_CYCLE,
        can_actuate_motor: canMotor,
        can_heat_water: canHeat,
        dispatched_payload: dispatched,
        suppressed_fields: suppressedFields,
        unresolved_constraints: [],
        reasons,
      };
    }

    // Fallback: Held for clarification
    reasons.push(`Ambiguous intent '${intent}' or command structure; held for clarification.`);
    return {
      status: GateStatus.HELD_FOR_CLARIFICATION,
      action: GateAction.REQUEST_CLARIFICATION,
      can_actuate_motor: false,
      can_heat_water: false,
      dispatched_payload: dispatched,
      suppressed_fields: suppressedFields,
      unresolved_constraints: [],
      reasons,
    };
  }

  public serializeToFrame(
    decision: GateDecision,
    resolvedPredictions: Record<string, unknown>,
    msgId: string = "cmd-studio-pc",
  ): StructuredFrame {
    const action = decision.action;
    const intent = String(decision.dispatched_payload["intent"] ?? resolvedPredictions["intent"] ?? "");
    const dispatched = decision.dispatched_payload;

    const settings: Record<string, unknown> = {};

    // Safety fix (2026-12-01): frames carry only settings the gate dispatched in an ACCEPTED decision.
    // Resolver predictions are never used as a fallback (they may hold suppressed/ungrounded values).
    void resolvedPredictions;
    const includeCandidateSettings = decision.status === GateStatus.ACCEPTED;
    const rawProg = includeCandidateSettings ? dispatched["program_concept"] : undefined;
    if (rawProg) settings["program"] = String(rawProg).toLowerCase();

    const rawTemp = includeCandidateSettings ? dispatched["temperature"] : undefined;
    if (rawTemp !== null && rawTemp !== undefined) {
      if (String(rawTemp).toUpperCase() === "COLD") settings["temperature"] = 0;
      else if (String(rawTemp).toUpperCase() === "WARM") settings["temperature"] = 40;
      else settings["temperature"] = Number(rawTemp);
    }

    const rawSpin = includeCandidateSettings ? dispatched["spin_speed"] : undefined;
    if (rawSpin !== null && rawSpin !== undefined) {
      if (String(rawSpin).toUpperCase() === "LOW") settings["spin"] = 400;
      else if (["MED", "MEDIUM"].includes(String(rawSpin).toUpperCase())) settings["spin"] = 800;
      else if (String(rawSpin).toUpperCase() === "HIGH") settings["spin"] = 1200;
      else settings["spin"] = Number(rawSpin);
    }

    const opts = includeCandidateSettings ? ((dispatched["options"] as string[]) || []) : [];
    if (opts.includes("PREWASH")) settings["prewash"] = true;
    if (opts.includes("EXTRA_RINSE")) settings["extraRinse"] = true;

    return {
      version: "1.0",
      msg_id: msgId,
      action,
      intent,
      safety: {
        can_actuate_motor: decision.can_actuate_motor,
        can_heat_water: decision.can_heat_water,
        gate_status: decision.status,
      },
      settings,
      control: {
        stop: action === GateAction.STOP_CYCLE || intent === "STOP",
        pause: action === GateAction.PAUSE_CYCLE || intent === "PAUSE",
        cancel: action === GateAction.CANCEL_CYCLE || intent === "CANCEL",
      },
      clarification: {
        reasons: decision.reasons,
        unresolved_constraints: decision.unresolved_constraints,
      },
    };
  }

  public serializeToCompactWokwi(
    decision: GateDecision,
    resolvedPredictions: Record<string, unknown>,
  ): CompactWokwiFrame {
    const intentStr = decision.action === GateAction.EXECUTE_CYCLE ? "EXECUTE_CYCLE" : decision.action;
    const compact: CompactWokwiFrame = {
      intent: intentStr,
      can_motor: decision.can_actuate_motor,
      can_heat: decision.can_heat_water,
    };

    // Safety fix (2026-12-01): only dispatched settings of an ACCEPTED decision, never resolver fallbacks.
    void resolvedPredictions;
    const accepted = decision.status === GateStatus.ACCEPTED;
    const prog = accepted ? decision.dispatched_payload["program_concept"] : undefined;
    if (prog) compact.program = String(prog).toUpperCase();

    const temp = accepted ? decision.dispatched_payload["temperature"] : undefined;
    if (temp !== null && temp !== undefined) {
      if (String(temp).toUpperCase() === "COLD") compact.temperature = 0;
      else if (String(temp).toUpperCase() === "WARM") compact.temperature = 40;
      else compact.temperature = Number(temp);
    }

    const spin = accepted ? decision.dispatched_payload["spin_speed"] : undefined;
    if (spin !== null && spin !== undefined) {
      if (String(spin).toUpperCase() === "LOW") compact.spin_speed = 400;
      else if (["MED", "MEDIUM"].includes(String(spin).toUpperCase())) compact.spin_speed = 800;
      else if (String(spin).toUpperCase() === "HIGH") compact.spin_speed = 1200;
      else compact.spin_speed = Number(spin);
    }

    if (decision.unresolved_constraints.length > 0) {
      compact.unresolved_constraints = decision.unresolved_constraints;
    }

    return compact;
  }
}
