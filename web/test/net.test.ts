import { expect, test } from "vitest";
import { forward, type Layer, type Weights } from "../src/net";

function layer(w: number[], b: number[], inSize: number, outSize: number): Layer {
  return { w: Float32Array.from(w), b: Float32Array.from(b), inSize, outSize };
}

test("tiny hand-worked network", () => {
  // Layer 1 is the identity, layer 2 the identity, layer 3 swaps and scales.
  // input [1,-1] -> h1 = relu([1,-1]) = [1,0] -> h2 = relu([1,0]) = [1,0]
  // logits = [0*1+1*0, 2*1+0*0] + [0,0] = [0,2]; softmax([0,2]) = [1,e^2]/(1+e^2)
  // so probs = [0.1192, 0.8808] and the argmax is class 1.
  const id = [1, 0, 0, 1];
  const weights: Weights = [
    layer(id, [0, 0], 2, 2),
    layer(id, [0, 0], 2, 2),
    layer([0, 1, 2, 0], [0, 0], 2, 2),
  ];
  const out = forward(weights, Float32Array.of(1, -1));
  expect(Array.from(out.h1)).toEqual([1, 0]);
  expect(Array.from(out.h2)).toEqual([1, 0]);
  expect(Array.from(out.logits)).toEqual([0, 2]);
  expect(out.probs[0] + out.probs[1]).toBeCloseTo(1, 6);
  expect(out.probs[1]).toBeCloseTo(0.8807971, 5);
  expect(out.probs[1]).toBeGreaterThan(out.probs[0]);
});

test("softmax is stable", () => {
  const id = [1, 0, 0, 1];
  const weights: Weights = [
    layer(id, [0, 0], 2, 2),
    layer(id, [0, 0], 2, 2),
    layer(id, [1000, 1001], 2, 2),
  ];
  const out = forward(weights, Float32Array.of(1, 1));
  for (const p of out.probs) expect(Number.isFinite(p)).toBe(true);
  expect(out.probs[0] + out.probs[1]).toBeCloseTo(1, 6);
});
