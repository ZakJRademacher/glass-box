import { expect, test } from "vitest";
import { bucketOf, columnYs, layoutDiagram, lineStyle, pixelPoint, radiusFor, waveProgress } from "../src/diagram";

test("pixelPoint maps a 28x28 index to the centre of its (row, col) cell in the picture", () => {
  const box = { x: 10, y: 20, size: 56 }; // 2px per cell
  expect(pixelPoint(0, box)).toEqual({ x: 11, y: 21 });
  expect(pixelPoint(29, box)).toEqual({ x: 13, y: 23 }); // row 1, col 1
  expect(pixelPoint(27, box)).toEqual({ x: 65, y: 21 }); // row 0, col 27
  expect(pixelPoint(783, box)).toEqual({ x: 65, y: 75 }); // row 27, col 27
});

test("columnYs spaces circles evenly, each centred in its slot", () => {
  expect(columnYs(4, 0, 40)).toEqual([5, 15, 25, 35]);
});

test("radiusFor is 0.4 x pitch, clamped", () => {
  expect(radiusFor(5, 1.5, 4)).toBe(2);
  expect(radiusFor(2, 1.5, 4)).toBe(1.5);
  expect(radiusFor(40, 8, 11)).toBe(11);
});

test("layoutDiagram: evenly spread columns, every neuron placed, nothing outside the canvas", () => {
  for (const [w, h] of [[686, 440], [379, 440], [301, 460]]) {
    const l = layoutDiagram(w, h);
    expect(l.l1.ys).toHaveLength(128);
    expect(l.l2.ys).toHaveLength(64);
    expect(l.out.ys).toHaveLength(10);
    const pictureRight = l.input.x + l.input.size;
    expect(l.l1.x - pictureRight).toBeCloseTo(l.l2.x - l.l1.x, 6);
    expect(l.out.x - l.l2.x).toBeCloseTo(l.l2.x - l.l1.x, 6);
    expect(l.bars.x).toBeGreaterThan(l.out.x + l.out.r);
    expect(l.bars.x + l.bars.width).toBeLessThanOrEqual(w);
    expect(l.input.y).toBeGreaterThanOrEqual(0);
    expect(l.input.y + l.input.size).toBeLessThanOrEqual(h);
    expect(l.l1.r).toBeGreaterThanOrEqual(1.5);
    expect(l.l1.r).toBeLessThanOrEqual(4);
    expect(l.l2.r).toBeGreaterThanOrEqual(2.5);
    expect(l.l2.r).toBeLessThanOrEqual(6);
    expect(l.out.r).toBeGreaterThanOrEqual(8);
    expect(l.out.r).toBeLessThanOrEqual(11);
    expect(l.labelPx).toBeGreaterThanOrEqual(11);
    expect(Math.max(...l.l1.ys) + l.l1.r).toBeLessThanOrEqual(l.bottom + 0.001);
  }
});

test("waveProgress runs six stages left to right over the total time", () => {
  expect(waveProgress(0, 600)).toEqual([0, 0, 0, 0, 0, 0]);
  expect(waveProgress(600, 600)).toEqual([1, 1, 1, 1, 1, 1]);
  const mid = waveProgress(300, 600);
  for (let s = 1; s < 6; s++) expect(mid[s]).toBeLessThanOrEqual(mid[s - 1]); // later stages trail
  expect(mid[0]).toBe(1);
  expect(mid[5]).toBe(0);
});

test("lineStyle maps strength to width 0.5-2px and opacity 0.08-0.9", () => {
  expect(lineStyle(0)).toEqual({ width: 0.5, alpha: 0.08 });
  expect(lineStyle(1)).toEqual({ width: 2, alpha: 0.9 });
  expect(lineStyle(5)).toEqual(lineStyle(1));
});

test("bucketOf groups strengths into n even bands so lines can be drawn in a few batches", () => {
  expect(bucketOf(0, 8)).toBe(0);
  expect(bucketOf(0.124, 8)).toBe(0);
  expect(bucketOf(0.126, 8)).toBe(1);
  expect(bucketOf(1, 8)).toBe(7);
});
