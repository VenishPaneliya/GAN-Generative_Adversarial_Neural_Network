import { describe, expect, it } from "vitest";
import { errorDetail } from "../api";
import { gridDims, parseSeed, SEED_MAX, sheetLayout } from "./sheet";

describe("gridDims", () => {
  it("picks the most square grid", () => {
    expect(gridDims(0)).toEqual({ cols: 0, rows: 0 });
    expect(gridDims(1)).toEqual({ cols: 1, rows: 1 });
    expect(gridDims(16)).toEqual({ cols: 4, rows: 4 });
    expect(gridDims(10)).toEqual({ cols: 4, rows: 3 });
  });
});

describe("sheetLayout", () => {
  it("places tiles with gaps", () => {
    const l = sheetLayout(3, 10, 2);
    expect(l.width).toBe(2 * 10 + 3 * 2);
    expect(l.height).toBe(2 * 10 + 3 * 2);
    expect(l.cells).toEqual([
      { x: 2, y: 2 },
      { x: 14, y: 2 },
      { x: 2, y: 14 },
    ]);
  });
});

describe("parseSeed", () => {
  it("accepts empty as random and rejects junk", () => {
    expect(parseSeed("")).toBeNull();
    expect(parseSeed(" 42 ")).toBe(42);
    expect(parseSeed(String(SEED_MAX))).toBe(SEED_MAX);
    expect(parseSeed(String(SEED_MAX + 1))).toBeUndefined();
    expect(parseSeed("-1")).toBeUndefined();
    expect(parseSeed("1e3")).toBeUndefined();
  });
});

describe("errorDetail", () => {
  it("reads FastAPI error shapes", () => {
    expect(errorDetail({ detail: "nope" }, "x")).toBe("nope");
    expect(errorDetail({ detail: [{ msg: "a" }, { msg: "b" }] }, "x")).toBe("a; b");
    expect(errorDetail(null, "fallback")).toBe("fallback");
  });
});
