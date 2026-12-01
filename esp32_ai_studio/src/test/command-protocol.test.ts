import { describe, expect, it } from "vitest";
import { FirmwareExecutionGate, GateAction, GateStatus } from "@/lib/washer/gate";
import { toWasherCommandV1 } from "@/lib/washer/command-protocol";

const gate = new FirmwareExecutionGate();

describe("versioned board command proposal", () => {
  it("maps only an accepted start payload and omits PC authorization claims", () => {
    const decision = gate.validateAndGate("Run cotton at 40°C", {
      intent: "START_CYCLE", program_concept: "COTTON", temperature: 40,
    });
    const command = toWasherCommandV1(decision, "test-1");
    expect(command).toEqual({
      version: 1,
      message_id: "test-1",
      action: "START_CYCLE",
      parameters: { program: "COTTON", temperature_c: 40 },
    });
    expect(JSON.stringify(command)).not.toMatch(/can_motor|can_heat|can_actuate|can_heat_water/);
  });

  it.each([
    [GateStatus.HELD_FOR_CLARIFICATION, GateAction.REQUEST_CLARIFICATION],
    [GateStatus.REJECTED, GateAction.REJECT_UNSUPPORTED],
  ] as const)("does not serialize %s decisions", (status, action) => {
    expect(toWasherCommandV1({
      status, action, can_actuate_motor: false, can_heat_water: false,
      dispatched_payload: {}, suppressed_fields: {}, unresolved_constraints: [], reasons: [],
    }, "test-2")).toBeNull();
  });

  it("keeps pause, stop and cancel as distinct actions", () => {
    for (const [text, intent, expected] of [
      ["Pause the wash", "PAUSE", "PAUSE_CYCLE"],
      ["Stop the cycle", "STOP", "STOP_CYCLE"],
      ["Cancel the cycle", "CANCEL", "CANCEL_CYCLE"],
    ] as const) {
      const decision = gate.validateAndGate(text, { intent });
      expect(toWasherCommandV1(decision, "lifecycle")?.action).toBe(expected);
    }
  });
});
