import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { expect, test } from "vitest";
import { MEAN, STD } from "../src/constants";
import { parseSnapshot, type Manifest } from "../src/model";
import { forward } from "../src/net";
import { prepare, roundHalfEven } from "../src/preprocess";

test("roundHalfEven matches Python round()", () => {
  const cases: [number, number][] = [[0.5, 0], [1.5, 2], [2.5, 2], [-0.5, 0], [-1.5, -2], [0.4, 0], [0.6, 1]];
  for (const [x, want] of cases) expect(Object.is(roundHalfEven(x) + 0, want + 0)).toBe(true);
});

function blank(w: number, h: number) {
  return new Float32Array(w * h);
}

function fillRect(a: Float32Array, w: number, r0: number, r1: number, c0: number, c1: number) {
  for (let r = r0; r < r1; r++) for (let c = c0; c < c1; c++) a[r * w + c] = 1;
}

function bbox(p: Float32Array) {
  let r0 = 28, r1 = -1, c0 = 28, c1 = -1;
  for (let r = 0; r < 28; r++)
    for (let c = 0; c < 28; c++)
      if (p[r * 28 + c] > 0) {
        r0 = Math.min(r0, r); r1 = Math.max(r1, r); c0 = Math.min(c0, c); c1 = Math.max(c1, c);
      }
  return { h: r1 - r0 + 1, w: c1 - c0 + 1 };
}

test("blank and tiny ink return null", () => {
  expect(prepare(blank(280, 280), 280, 280)).toBeNull();
  const dot = blank(280, 280);
  fillRect(dot, 280, 100, 103, 100, 103);
  expect(prepare(dot, 280, 280)).toBeNull();
});

test("keeps aspect ratio", () => {
  const t = blank(280, 280);
  fillRect(t, 280, 50, 150, 90, 100); // 100 tall, 10 wide
  const out = prepare(t, 280, 280)!;
  const b = bbox(out.pixels);
  expect(Math.abs(b.h - 20)).toBeLessThanOrEqual(1);
  expect(Math.abs(b.w - 2)).toBeLessThanOrEqual(1);
});

test("centres by mass", () => {
  const a = blank(280, 280);
  fillRect(a, 280, 0, 60, 0, 60);
  const out = prepare(a, 280, 280)!;
  let m = 0, mr = 0, mc = 0;
  for (let r = 0; r < 28; r++)
    for (let c = 0; c < 28; c++) {
      const v = out.pixels[r * 28 + c];
      m += v; mr += v * r; mc += v * c;
    }
  expect(Math.abs(mr / m - 13.5)).toBeLessThan(1);
  expect(Math.abs(mc / m - 13.5)).toBeLessThan(1);
  expect(out.input[0]).toBeCloseTo((0 - MEAN) / STD, 6);
});

test("matches the Python reference", () => {
  const cases: { name: string; height: number; width: number; ink: number[]; expected: number[] | null }[] =
    JSON.parse(readFileSync(resolve(__dirname, "fixtures/prepare_fixtures.json"), "utf8"));
  expect(cases.length).toBeGreaterThan(0);
  for (const c of cases) {
    const out = prepare(Float32Array.from(c.ink), c.width, c.height);
    if (c.expected === null) {
      expect(out, c.name).toBeNull();
      continue;
    }
    expect(out, c.name).not.toBeNull();
    expect(out!.pixels.length).toBe(784);
    for (let i = 0; i < 784; i++) {
      expect(Math.abs(out!.pixels[i] - c.expected[i]), `${c.name} @${i}`).toBeLessThan(1e-6);
    }
  }
});

const dir = resolve(__dirname, "../public/model");
const manifest: Manifest = JSON.parse(readFileSync(resolve(dir, "manifest.json"), "utf8"));
const bytes = readFileSync(resolve(dir, manifest.snapshots[manifest.snapshots.length - 1].file));
const weights = parseSnapshot(
  bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer,
  manifest,
);
const digits = (JSON.parse(readFileSync(resolve(dir, "fixtures.json"), "utf8")) as { pixels: number[]; label: number }[]).filter(
  (f) => f.label >= 0,
);

function place(pixels: number[], scale: number, size: number, top: number, left: number) {
  const canvas = new Float32Array(size * size);
  for (let r = 0; r < 28 * scale; r++)
    for (let c = 0; c < 28 * scale; c++)
      canvas[(top + r) * size + left + c] = pixels[Math.floor(r / scale) * 28 + Math.floor(c / scale)];
  return canvas;
}

function score(scale: number, size: number, top: number, left: number) {
  let ok = 0;
  for (const f of digits) {
    const out = prepare(place(f.pixels, scale, size, top, left), size, size);
    if (!out) continue;
    const { probs } = forward(weights, out.input);
    if (probs.indexOf(Math.max(...probs)) === f.label) ok++;
  }
  return ok;
}

test("fixture digits survive being moved and resized", () => {
  expect(digits.length).toBe(25);
  const corner = score(6, 280, 0, 0); // x6 in the top-left corner
  const offset = score(6, 280, 60, 90); // x6 translated away from the corner
  const full = score(10, 280, 0, 0); // x10 fills the whole canvas
  expect(corner).toBeGreaterThanOrEqual(23);
  expect(offset).toBeGreaterThanOrEqual(23);
  expect(full).toBeGreaterThanOrEqual(23);
});
