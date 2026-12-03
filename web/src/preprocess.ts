// Turns a drawing into a 28x28 MNIST-style input. Mirrors glassbox/prepare.py step by step.
import { MEAN, STD } from "./constants";

const INK = 0.1;
const MIN_INK_AT_280 = 30;
const SIDE = 20;
const CANVAS = 28;
const CENTRE = 13.5;

// Python's round(): halves go to the even neighbour (Math.round rounds them up).
export function roundHalfEven(x: number): number {
  const f = Math.floor(x);
  const diff = x - f;
  if (diff < 0.5) return f;
  if (diff > 0.5) return f + 1;
  return f % 2 === 0 ? f : f + 1;
}

export function prepare(
  ink: Float32Array,
  width: number,
  height: number,
): { pixels: Float32Array; input: Float32Array } | null {
  // 1. Count ink.
  let count = 0;
  let r0 = height, r1 = -1, c0 = width, c1 = -1;
  for (let r = 0; r < height; r++)
    for (let c = 0; c < width; c++)
      if (ink[r * width + c] > INK) {
        count++;
        if (r < r0) r0 = r;
        if (r > r1) r1 = r;
        if (c < c0) c0 = c;
        if (c > c1) c1 = c;
      }
  if (count < Math.max(1, (MIN_INK_AT_280 * height * width) / (280 * 280))) return null;

  // 2. Crop to the bounding box.
  const ch = r1 - r0 + 1;
  const cw = c1 - c0 + 1;

  // 3. Area-average resize (adaptive average pooling), longer side to 20.
  let nh: number, nw: number;
  if (ch >= cw) {
    nh = SIDE;
    nw = Math.max(1, roundHalfEven((cw * SIDE) / ch));
  } else {
    nw = SIDE;
    nh = Math.max(1, roundHalfEven((ch * SIDE) / cw));
  }
  const small = new Float32Array(nh * nw);
  for (let i = 0; i < nh; i++) {
    const ra = Math.floor((i * ch) / nh);
    const rb = Math.ceil(((i + 1) * ch) / nh);
    for (let j = 0; j < nw; j++) {
      const ca = Math.floor((j * cw) / nw);
      const cb = Math.ceil(((j + 1) * cw) / nw);
      let sum = 0;
      for (let r = ra; r < rb; r++) for (let c = ca; c < cb; c++) sum += ink[(r0 + r) * width + c0 + c];
      small[i * nw + j] = sum / ((rb - ra) * (cb - ca));
    }
  }

  // 4. Paste into a 28x28 canvas.
  const canvas = new Float32Array(CANVAS * CANVAS);
  const top = Math.floor((CANVAS - nh) / 2);
  const left = Math.floor((CANVAS - nw) / 2);
  for (let i = 0; i < nh; i++) for (let j = 0; j < nw; j++) canvas[(top + i) * CANVAS + left + j] = small[i * nw + j];

  // 5. Centre of mass, then shift (clamped so no ink leaves the canvas).
  let total = 0, mr = 0, mc = 0;
  let yMin = CANVAS, yMax = -1, xMin = CANVAS, xMax = -1;
  for (let r = 0; r < CANVAS; r++)
    for (let c = 0; c < CANVAS; c++) {
      const v = canvas[r * CANVAS + c];
      total += v;
      mr += v * r;
      mc += v * c;
      if (v > 0) {
        if (r < yMin) yMin = r;
        if (r > yMax) yMax = r;
        if (c < xMin) xMin = c;
        if (c > xMax) xMax = c;
      }
    }
  const dr = Math.max(-yMin, Math.min(CANVAS - 1 - yMax, roundHalfEven(CENTRE - mr / total)));
  const dc = Math.max(-xMin, Math.min(CANVAS - 1 - xMax, roundHalfEven(CENTRE - mc / total)));
  const pixels = new Float32Array(CANVAS * CANVAS);
  for (let r = 0; r < CANVAS; r++)
    for (let c = 0; c < CANVAS; c++) {
      const v = canvas[r * CANVAS + c];
      if (v === 0) continue;
      const nr = (((r + dr) % CANVAS) + CANVAS) % CANVAS;
      const nc = (((c + dc) % CANVAS) + CANVAS) % CANVAS;
      pixels[nr * CANVAS + nc] = Math.min(1, Math.max(0, v));
    }

  // 6. Normalise for the network.
  const input = Float32Array.from(pixels, (p) => (p - MEAN) / STD);
  return { pixels, input };
}
