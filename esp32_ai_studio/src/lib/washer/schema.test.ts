import { describe, expect, it } from "vitest";
import { parseModelOutput, validateSettings } from "./schema";

const P = "Wash my cotton clothes at 40°C, use a gentle cycle, and do not enable pre-wash.";

describe("washer validation", () => {
  it("never validates pre-wash on when the user said not to", () => {
    const v = validateSettings({ program: "cotton", temperature: 40, prewash: true }, P);
    expect(v.settings.prewash).toBe(false);
    expect(v.sources.prewash).toBe("corrected");
  });
  it("enforces the requested temperature", () => {
    expect(validateSettings({ temperature: 60 }, P).settings.temperature).toBe(40);
  });
  it("enforces gentle intensity and cotton program", () => {
    const v = validateSettings({ program: "synthetics", intensity: "normal" }, P);
    expect(v.settings.program).toBe("cotton");
    expect(v.settings.intensity).toBe("gentle");
  });
  it("caps wool at 40°C and 800 rpm", () => {
    const v = validateSettings({ program: "wool", temperature: 90, spin: 1400 }, "wash it");
    expect(v.settings.temperature).toBe(40);
    expect(v.settings.spin).toBe(800);
  });
  it("extracts JSON from chatty output and rejects garbage", () => {
    expect(parseModelOutput('Sure! {"program":"eco","spin":800} done').ok).toBe(true);
    expect(parseModelOutput("I cannot help with that.").ok).toBe(false);
  });
});
