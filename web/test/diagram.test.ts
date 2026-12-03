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
    // Every column's bottom disc stays above the band kept for the "cut-off" label, and the label
    // (11px text on the baseline cutLabelY) sits inside that band.
    for (const col of [l.l1, l.l2, l.out]) {
      expect(Math.max(...col.ys) + col.r).toBeLessThanOrEqual(l.bottom + 1e-9);
      expect(Math.min(...col.ys) - col.r).toBeGreaterThanOrEqual(l.top - 1e-9);
    }
    expect(l.cutLabelY - 11).toBeGreaterThanOrEqual(l.bottom);
    expect(l.cutLabelY).toBeLessThanOrEqual(h);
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

test("lineStyle can be capped, for the lighter picture-to-first-layer fan", () => {
  expect(lineStyle(1, 1.2, 0.45)).toEqual({ width: 1.2, alpha: 0.45 });
  expect(lineStyle(0, 1.2, 0.45)).toEqual({ width: 0.5, alpha: 0.08 });
});

test("the first layer is a staggered double column: all 128 in order, discs at least 2.5px across", () => {
  for (const [w, h, gap] of [[687, 440, 7], [301, 460, 5]]) {
    const { l1 } = layoutDiagram(w, h);
    expect(l1.xs).toHaveLength(128);
    l1.xs.forEach((x, k) => expect(x).toBeCloseTo(k % 2 === 0 ? l1.x - gap / 2 : l1.x + gap / 2, 6));
    for (let k = 1; k < 128; k++) expect(l1.ys[k]).toBeGreaterThan(l1.ys[k - 1]);
    expect(2 * l1.r).toBeGreaterThanOrEqual(2.5);
    expect(l1.ys[2] - l1.ys[0]).toBeGreaterThanOrEqual(2 * l1.r); // same-side neighbours don't touch
  }
  // The other columns stay single.
  const { l2, out } = layoutDiagram(687, 440);
  expect(new Set(l2.xs)).toEqual(new Set([l2.x]));
  expect(new Set(out.xs)).toEqual(new Set([out.x]));
});

test("at desktop width the gaps between columns are wide (about 160px on the 1280 page)", () => {
  const l = layoutDiagram(687, 440);
  expect(l.l2.x - l.l1.x).toBeGreaterThanOrEqual(155);
});

test("bucketOf groups strengths into n even bands so lines can be drawn in a few batches", () => {
  expect(bucketOf(0, 8)).toBe(0);
  expect(bucketOf(0.124, 8)).toBe(0);
  expect(bucketOf(0.126, 8)).toBe(1);
  expect(bucketOf(1, 8)).toBe(7);
});
