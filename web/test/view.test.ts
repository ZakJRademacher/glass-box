import { expect, test } from "vitest";
import { verdict, brightness, percent } from "../src/view";

const probs = (top: number, p: number) => {
  const out = new Float32Array(10).fill((1 - p) / 9);
  out[top] = p;
  return out;
};

test("verdict picks the top digit when it clears the cut-off", () => {
  const v = verdict(probs(1, 0.9), 0.8);
  expect(v.label).toBe(1);
  expect(v.confidence).toBeCloseTo(0.9, 5);
});

test("verdict says not sure below the cut-off", () => {
  const v = verdict(probs(1, 0.9), 0.95);
  expect(v.label).toBeNull();
  expect(v.confidence).toBeCloseTo(0.9, 5);
});

test("brightness scales by the layer max and is dark when all zero", () => {
  expect(brightness(new Float32Array([0, 2, 4]))).toEqual([0, 0.5, 1]);
  expect(brightness(new Float32Array([0, 0]))).toEqual([0, 0]);
});

test("percent formats a fraction", () => {
  expect(percent(0.9777)).toBe("97.8%");
});

import { compactText } from "../src/view";

test("compactText joins the answer and confidence on one line", () => {
  expect(compactText({ big: "3", small: "96% sure", chosen: 3 })).toBe("3 · 96% sure");
  expect(compactText({ big: "I'm not sure", small: "", chosen: null })).toBe("I'm not sure");
  expect(compactText({ big: "Draw a digit", small: "", chosen: null })).toBe("Draw a digit");
});
