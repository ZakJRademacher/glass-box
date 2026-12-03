import { expect, test } from "vitest";
import type { Layer } from "../src/net";
import { hiddenLinks, inputLinks, largestWeights, outputLinks, topContributions, topK } from "../src/signals";

const layer = (rows: number[][]): Layer => ({
  w: Float32Array.from(rows.flat()),
  b: new Float32Array(rows.length),
  inSize: rows[0].length,
  outSize: rows.length,
});
const f32 = (xs: number[]) => Float32Array.from(xs);
const sorted = <T extends { from: number; to: number }>(xs: T[]) =>
  [...xs].sort((a, b) => a.to - b.to || a.from - b.from);

test("topK returns the indices of the k largest positive scores, biggest first, ties to the lower index", () => {
  const s = [3, -1, 5, 0, 5, 2];
  expect(topK(s.length, (i) => s[i], 3)).toEqual([2, 4, 0]);
  expect(topK(s.length, (i) => s[i], 10)).toEqual([2, 4, 0, 5]); // zero and negative never count
  expect(topK(s.length, (i) => s[i], 0)).toEqual([]);
});

test("topK on a long list matches a full sort", () => {
  const n = 5000;
  const s = Array.from({ length: n }, (_, i) => Math.sin(i * 12.9898) * 43758.5453 % 1);
  const want = Array.from({ length: n }, (_, i) => i)
    .filter((i) => s[i] > 0)
    .sort((a, b) => s[b] - s[a] || a - b)
    .slice(0, 300);
  expect(topK(n, (i) => s[i], 300)).toEqual(want);
});

test("topContributions keeps the largest positive weight x activation terms, biggest first", () => {
  // Row 1 of a 2x4 layer: [1, -2, 0.5, 3]; activations [2, 1, 6, 0.5]
  // terms: 1*2 = 2, -2*1 = -2, 0.5*6 = 3, 3*0.5 = 1.5
  const w = f32([9, 9, 9, 9, 1, -2, 0.5, 3]);
  const acts = f32([2, 1, 6, 0.5]);
  expect(topContributions(w, 4, 1, acts, 2)).toEqual([
    { index: 2, value: 3 },
    { index: 0, value: 2 },
  ]);
  expect(topContributions(w, 4, 1, acts, 5)).toEqual([
    { index: 2, value: 3 },
    { index: 0, value: 2 },
    { index: 3, value: 1.5 },
  ]);
  expect(topContributions(w, 4, 1, new Float32Array(4), 3)).toEqual([]);
});

test("largestWeights picks the largest |w| (negatives too), as from-input, to-output pairs", () => {
  // out 0: [0.1, -0.9, 0.3]; out 1: [0.5, 0.2, -0.4]
  const l = layer([[0.1, -0.9, 0.3], [0.5, 0.2, -0.4]]);
  const got = largestWeights(l, 3);
  expect(got.map(({ from, to }) => [from, to])).toEqual([[1, 0], [0, 1], [2, 1]]);
  expect(got[0].strength).toBeCloseTo(1, 6);
  expect(got[2].strength).toBeCloseTo(0.4 / 0.9, 6);
});

test("inputLinks: the most active first-layer neurons, each with its strongest ink pixels", () => {
  // A 4-pixel picture and 3 first-layer neurons.
  const w1 = layer([
    [1, 2, 3, 4], // neuron 0 (activation 5)
    [4, 0, -1, 1], // neuron 1 (activation 0: never chosen)
    [0, 1, 1, 0.5], // neuron 2 (activation 2)
  ]);
  const ink = f32([0.5, 1, 0, 1]); // pixel 2 has no ink, so it never starts a line
  const h1 = f32([5, 0, 2]);
  // neuron 0 terms: 0.5, 2, 0, 4 -> top 2: p3 (4), p1 (2).  neuron 2 terms: 0, 1, 0, 0.5 -> p1 (1), p3 (0.5)
  const got = inputLinks(w1, ink, h1, 2, 2);
  expect(sorted(got)).toEqual([
    { from: 1, to: 0, strength: 2 / 4 },
    { from: 3, to: 0, strength: 1 },
    { from: 1, to: 2, strength: 1 / 4 },
    { from: 3, to: 2, strength: 0.5 / 4 },
  ]);
  expect(inputLinks(w1, ink, h1, 1, 3).every((l) => l.to === 0)).toBe(true);
  expect(inputLinks(w1, new Float32Array(4), h1, 2, 3)).toEqual([]);
});

test("hiddenLinks: the largest positive w2[j][i] * h1[i] terms over the whole layer pair", () => {
  const w2 = layer([
    [1, -1, 2], // j=0: terms 1*3=3, -1*1=-1, 2*0=0
    [0.5, 4, 1], // j=1: terms 1.5, 4, 0
  ]);
  const h1 = f32([3, 1, 0]);
  expect(sorted(hiddenLinks(w2, h1, 2))).toEqual([
    { from: 0, to: 0, strength: 3 / 4 },
    { from: 1, to: 1, strength: 1 },
  ]);
  expect(hiddenLinks(w2, h1, 10)).toHaveLength(3);
});

test("outputLinks: every positive term; lines into the winner are emphasised, the rest dimmed", () => {
  const w3 = layer([
    [1, 2], // class 0: terms 1*1=1, 2*2=4
    [3, -1], // class 1: terms 3, -2
  ]);
  const h2 = f32([1, 2]);
  expect(sorted(outputLinks(w3, h2, null))).toEqual([
    { from: 0, to: 0, strength: 1 / 4 },
    { from: 1, to: 0, strength: 1 },
    { from: 0, to: 1, strength: 3 / 4 },
  ]);
  // Winner 1: its own lines scale to its own largest term; the others are dimmed to 35%.
  const won = sorted(outputLinks(w3, h2, 1));
  expect(won[0]).toEqual({ from: 0, to: 0, strength: 0.35 * (1 / 4) });
  expect(won[1]).toEqual({ from: 1, to: 0, strength: 0.35 });
  expect(won[2]).toEqual({ from: 0, to: 1, strength: 1 });
});
