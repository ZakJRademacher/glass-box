import { expect, test } from "vitest";
import type { Activations, Layer, Weights } from "../src/net";
import { curvePath, isRowLayout, strokeFor, topContributions, traceSignal } from "../src/signals";

const layer = (rows: number[][]): Layer => ({
  w: Float32Array.from(rows.flat()),
  b: new Float32Array(rows.length),
  inSize: rows[0].length,
  outSize: rows.length,
});

test("topContributions keeps the largest positive weight x activation terms, biggest first", () => {
  // Row 1 of a 2x4 layer: [1, -2, 0.5, 3]; activations [2, 1, 6, 0.5]
  // terms: 1*2 = 2, -2*1 = -2, 0.5*6 = 3, 3*0.5 = 1.5
  const w = Float32Array.from([9, 9, 9, 9, 1, -2, 0.5, 3]);
  const acts = Float32Array.from([2, 1, 6, 0.5]);
  expect(topContributions(w, 4, 1, acts, 2)).toEqual([
    { index: 2, value: 3 },
    { index: 0, value: 2 },
  ]);
  // Asking for more than exist: negatives and zeros are never included.
  expect(topContributions(w, 4, 1, acts, 5)).toEqual([
    { index: 2, value: 3 },
    { index: 0, value: 2 },
    { index: 3, value: 1.5 },
  ]);
  expect(topContributions(w, 4, 1, new Float32Array(4), 3)).toEqual([]);
});

test("traceSignal follows the winner back through both layers, strengths relative to the largest", () => {
  const dummy = layer([[0]]);
  // Second layer (h1 -> h2): 2 neurons, 3 inputs. Output layer (h2 -> logits): 2 classes, 2 inputs.
  const weights: Weights = [dummy, layer([[3, -1, 1], [1, 1, 5]]), layer([[0, 0], [2, 1]])];
  const acts: Activations = {
    h1: Float32Array.from([1, 2, 0]),
    h2: Float32Array.from([1, 3]),
    logits: new Float32Array(2),
    probs: new Float32Array(2),
  };
  // Class 1: h2 terms 2*1 = 2 (j=0), 1*3 = 3 (j=1).
  // j=1: h1 terms 1*1 = 1, 1*2 = 2, 5*0 = 0.  j=0: 3*1 = 3, -1*2 = -2, 1*0 = 0.
  const s = traceSignal(weights, acts, 1);
  expect(s.outputs).toEqual([
    { j: 1, strength: 1 },
    { j: 0, strength: 2 / 3 },
  ]);
  expect(s.links).toEqual([
    { i: 1, j: 1, strength: 2 / 3 },
    { i: 0, j: 1, strength: 1 / 3 },
    { i: 0, j: 0, strength: 1 },
  ]);
});

test("traceSignal keeps only the top 6 second-layer and top 3 first-layer neurons by default", () => {
  const n = 10;
  const ones = (r: number, c: number) => Array.from({ length: r }, () => new Array(c).fill(1));
  const weights: Weights = [layer([[0]]), layer(ones(n, n)), layer(ones(2, n))];
  const ramp = Float32Array.from({ length: n }, (_, k) => k + 1);
  const s = traceSignal(weights, { h1: ramp, h2: ramp, logits: new Float32Array(2), probs: new Float32Array(2) }, 0);
  expect(s.outputs.map((o) => o.j)).toEqual([9, 8, 7, 6, 5, 4]);
  expect(s.links).toHaveLength(18);
  expect(s.links.slice(0, 3).map((l) => l.i)).toEqual([9, 8, 7]);
});

test("curvePath bends along the direction of flow", () => {
  expect(curvePath({ x: 0, y: 0 }, { x: 100, y: 40 }, true)).toBe("M0 0 C50 0 50 40 100 40");
  expect(curvePath({ x: 0, y: 0 }, { x: 100, y: 40 }, false)).toBe("M0 0 C0 20 100 20 100 40");
  expect(curvePath({ x: 1.26, y: 2 }, { x: 3, y: 4.04 }, true)).toBe("M1.3 2 C2.1 2 2.1 4 3 4");
});

test("curvePath with a span runs straight to the gap, bends only inside it, then runs straight on", () => {
  expect(curvePath({ x: 0, y: 0 }, { x: 100, y: 40 }, true, { from: 30, to: 70 })).toBe("M0 0 L30 0 C50 0 50 40 70 40 L100 40");
  expect(curvePath({ x: 0, y: 0 }, { x: 100, y: 40 }, false, { from: 10, to: 30 })).toBe("M0 0 L0 10 C0 20 100 20 100 30 L100 40");
  // A span outside the two points is clamped to them.
  expect(curvePath({ x: 0, y: 0 }, { x: 100, y: 40 }, true, { from: -20, to: 140 })).toBe("M0 0 L0 0 C50 0 50 40 100 40 L100 40");
});

test("strokeFor scales width and opacity with strength, clamped to 0..1", () => {
  expect(strokeFor(1)).toEqual({ width: 2.75, opacity: 0.85 });
  expect(strokeFor(0)).toEqual({ width: 0.75, opacity: 0.18 });
  expect(strokeFor(2)).toEqual(strokeFor(1));
  const half = strokeFor(0.5);
  expect(half.width).toBeCloseTo(1.75, 6);
  expect(half.opacity).toBeCloseTo(0.515, 6);
});

test("isRowLayout is true when the next stage sits to the right", () => {
  expect(isRowLayout({ right: 300 }, { left: 340 })).toBe(true);
  expect(isRowLayout({ right: 300 }, { left: 0 })).toBe(false);
});
