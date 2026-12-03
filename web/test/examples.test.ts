import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { expect, test } from "vitest";
import { inkFromRed, inkRGB, PAD_SIZE } from "../src/draw";
import { exampleCaption, exampleOrder, upscale } from "../src/examples";
import { prepare } from "../src/preprocess";

test("exampleOrder alternates digit and non-digit, then appends whatever is left", () => {
  expect(exampleOrder([1, 7, -1, 3, -1])).toEqual([0, 2, 1, 4, 3]);
  expect(exampleOrder([-1, -1, 5])).toEqual([2, 0, 1]);
  expect(exampleOrder([])).toEqual([]);
});

test("exampleCaption says what the example was", () => {
  expect(exampleCaption(7)).toBe("Example: a handwritten 7");
  expect(exampleCaption(0)).toBe("Example: a handwritten 0");
  expect(exampleCaption(-1)).toBe("Example: not a digit");
});

test("upscale repeats each pixel into a factor x factor block", () => {
  const out = upscale(Float32Array.from([0, 1, 0.5, 0]), 2, 2);
  expect(Array.from(out)).toEqual([0, 0, 1, 1, 0, 0, 1, 1, 0.5, 0.5, 0, 0, 0.5, 0.5, 0, 0]);
});

test("an example painted on the pad keeps its pixels and gives prepare a drawing", () => {
  const dir = resolve(__dirname, "../public/model");
  const fixtures: { pixels: number[] }[] = JSON.parse(readFileSync(resolve(dir, "fixtures.json"), "utf8"));
  const factor = PAD_SIZE / 28;
  for (const f of fixtures) {
    // What the pad holds after painting: each value goes through an 8-bit canvas colour and back.
    const painted = Float32Array.from(upscale(Float32Array.from(f.pixels), 28, factor), (v) => inkFromRed(inkRGB(v)[0]));
    // Every 10x10 block still holds its fixture pixel, to within one 8-bit step.
    for (let i = 0; i < 784; i++) {
      const r = Math.floor(i / 28) * factor + factor / 2;
      const c = (i % 28) * factor + factor / 2;
      expect(Math.abs(painted[r * PAD_SIZE + c] - f.pixels[i])).toBeLessThan(1 / 200);
    }
    expect(prepare(painted, PAD_SIZE, PAD_SIZE)).not.toBeNull();
  }
});
