import { expect, test } from "vitest";
import type { Activations } from "../src/net";
import { brightness, compactText, messageFor, percent, trainingText, verdict } from "../src/view";

const probs = (top: number, p: number) => {
  const out = new Float32Array(10).fill((1 - p) / 9);
  out[top] = p;
  return out;
};

const result = (p: Float32Array): Activations => ({
  h1: new Float32Array(128),
  h2: new Float32Array(64),
  logits: new Float32Array(10),
  probs: p,
});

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

test("messageFor words the empty, sure and not-sure answers", () => {
  expect(messageFor(null, 0.5)).toEqual({
    state: "empty",
    big: "–",
    small: "Draw a digit from 0 to 9.",
    chosen: null,
    said: "Draw a digit from 0 to 9.",
  });
  expect(messageFor(result(probs(3, 0.962)), 0.5)).toEqual({
    state: "sure",
    big: "3",
    small: "96% sure",
    chosen: 3,
    said: "It reads 3, 96% sure.",
  });
  expect(messageFor(result(probs(3, 0.4)), 0.5)).toEqual({
    state: "unsure",
    big: "?",
    small: "Not sure. That doesn’t look like a digit.",
    chosen: null,
    said: "Not sure. That doesn’t look like a digit.",
  });
});

test("compactText gives a mark and a short note for the narrow-screen answer", () => {
  expect(compactText(messageFor(result(probs(3, 0.962)), 0.5))).toEqual({ mark: "3", note: "96% sure" });
  expect(compactText(messageFor(result(probs(3, 0.4)), 0.5))).toEqual({ mark: "?", note: "Not sure" });
  expect(compactText(messageFor(null, 0.5))).toEqual({ mark: "", note: "Draw a digit" });
});

test("trainingText words the step and both scores", () => {
  const snap = { step: 50, file: "", digit_accuracy: 0.8745, threshold: 0.25, junk_caught: 0.3855 };
  expect(trainingText(snap, 2150)).toEqual({
    step: "Step 50 of 2,150",
    digits: "87.5% of digits read correctly",
    junk: "38.6% of new scribbles caught",
  });
});
