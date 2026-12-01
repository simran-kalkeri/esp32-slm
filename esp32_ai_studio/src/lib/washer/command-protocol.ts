import type { GateDecision } from "./gate";

export const COMMAND_PROTOCOL_VERSION = 1 as const;

export type WasherAction =
  | "START_CYCLE" | "STOP_CYCLE" | "PAUSE_CYCLE" | "RESUME_CYCLE"
  | "CANCEL_CYCLE" | "SELECT_PROGRAM" | "SET_SETTINGS";

export interface WasherCommandV1 {
  version: typeof COMMAND_PROTOCOL_VERSION;
  message_id: string;
  action: WasherAction;
  parameters: Record<string, unknown>;
}

/** Build a serializable command proposal only from an ACCEPTED gate payload.
 * Actuator authorization is deliberately absent; the board must derive it.
 */
export function toWasherCommandV1(decision: GateDecision, messageId: string): WasherCommandV1 | null {
  if (decision.status !== "ACCEPTED") return null;
  const payload = decision.dispatched_payload;
  const intent = String(payload.intent ?? "");
  let action: WasherAction;
  if (decision.action === "EXECUTE_CYCLE") action = intent === "RESUME" ? "RESUME_CYCLE" : "START_CYCLE";
  else if (decision.action === "STOP_CYCLE") action = "STOP_CYCLE";
  else if (decision.action === "PAUSE_CYCLE") action = "PAUSE_CYCLE";
  else if (decision.action === "CANCEL_CYCLE") action = "CANCEL_CYCLE";
  else if (decision.action === "SET_PARAMETER") action = intent === "SELECT_PROGRAM" ? "SELECT_PROGRAM" : "SET_SETTINGS";
  else return null;

  const parameters: Record<string, unknown> = {};
  if (payload.program_concept != null) parameters.program = String(payload.program_concept).toUpperCase();
  if (payload.temperature != null) parameters.temperature_c = payload.temperature;
  if (payload.spin_speed != null) parameters.spin_rpm = payload.spin_speed;
  if (Array.isArray(payload.options) && payload.options.length) parameters.options = payload.options;
  if (Array.isArray(payload.disabled_options) && payload.disabled_options.length) parameters.disabled_options = payload.disabled_options;
  return { version: COMMAND_PROTOCOL_VERSION, message_id: messageId, action, parameters };
}
