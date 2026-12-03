import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { expect, test } from "vitest";
import { MEAN, STD } from "../src/constants";
import { parseSnapshot, type Manifest } from "../src/model";
import { forward } from "../src/net";

const dir = resolve(__dirname, "../public/model");
const manifest: Manifest = JSON.parse(readFileSync(resolve(dir, "manifest.json"), "utf8"));
const last = manifest.snapshots[manifest.snapshots.length - 1];
const bytes = readFileSync(resolve(dir, last.file));
const buf = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
const fixtures: Record<string, unknown>[] = JSON.parse(readFileSync(resolve(dir, "fixtures.json"), "utf8"));

test("snapshot has the right size", () => {
  expect(bytes.byteLength).toBe(437544);
  expect(() => parseSnapshot(buf.slice(0, 100), manifest)).toThrow(/bytes/);
});

test("manifest mean and std match the browser's constants", () => {
  expect(manifest.mean).toBe(MEAN);
  expect(manifest.std).toBe(STD);
});

test("browser normalisation of each fixture's pixels matches the fixture's input", () => {
  for (const f of fixtures) {
    const pixels = f.pixels as number[];
    const input = f.input as number[];
    expect(pixels.length).toBe(784);
    expect(input.length).toBe(784);
    pixels.forEach((p, i) => {
      expect(Math.abs(Math.fround((p - MEAN) / STD) - input[i])).toBeLessThan(1e-6);
    });
  }
});

test("bad manifest layer sizes are rejected", () => {
  const bad: Manifest = { ...manifest, layers: [manifest.layers[0], { ...manifest.layers[1], in: 100 }, manifest.layers[2]] };
  expect(() => parseSnapshot(buf, bad)).toThrow(/inputs/);
  expect(() => parseSnapshot(buf, { ...manifest, layers: manifest.layers.slice(0, 2) })).toThrow(/3/);
});

test("browser forward pass matches PyTorch on all 50 fixtures", () => {
  const weights = parseSnapshot(buf, manifest);
  expect(fixtures.length).toBe(50);
  const maxDiff: Record<string, number> = { h1: 0, h2: 0, logits: 0, probs: 0 };
  for (const f of fixtures) {
    const out = forward(weights, Float32Array.from(f.input as number[]));
    for (const key of ["h1", "h2", "logits", "probs"] as const) {
      const want = f[key] as number[];
      expect(out[key].length).toBe(want.length);
      want.forEach((v, i) => {
        maxDiff[key] = Math.max(maxDiff[key], Math.abs(out[key][i] - v));
        expect(Math.abs(out[key][i] - v)).toBeLessThan(1e-5);
      });
    }
  }
  for (const key of Object.keys(maxDiff)) expect(maxDiff[key]).toBeLessThan(1e-5);
});
