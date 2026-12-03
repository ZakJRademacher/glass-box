import { expect, test } from "vitest";
import { replayNext, replayStart } from "../src/replay";

test("replay starts from the beginning when the slider is at the end, else from where it is", () => {
  expect(replayStart(14, 15)).toBe(0);
  expect(replayStart(5, 15)).toBe(5);
  expect(replayStart(0, 15)).toBe(0);
});

test("replay steps one snapshot at a time and stops on the last", () => {
  const seen = [replayStart(14, 15)];
  for (let i = replayNext(seen[0], 15); i !== null; i = replayNext(i, 15)) seen.push(i);
  expect(seen).toEqual(Array.from({ length: 15 }, (_, k) => k));
  expect(replayNext(14, 15)).toBeNull();
});
