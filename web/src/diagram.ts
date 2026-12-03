// The network diagram: one canvas with the 28x28 picture, a column of circles per layer, the ten
// outputs with their bars, and the connections between them.
import { inkRGB } from "./draw";
import type { Link } from "./signals";
import { brightness } from "./view";

type Point = { x: number; y: number };
export type Box = { x: number; y: number; size: number };
// x is the column's centre; xs[k] is where neuron k sits (the first layer alternates either side).
export type Column = { x: number; xs: number[]; ys: number[]; r: number };
export type Layout = {
  width: number;
  height: number;
  top: number;
  bottom: number;
  input: Box;
  l1: Column;
  l2: Column;
  out: Column;
  bars: { x: number; width: number };
  labelPx: number;
  cutLabelY: number; // baseline of the "cut-off" label, in the band below `bottom`
};

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

// The centre of pixel p's cell in the 28x28 picture drawn in box.
export function pixelPoint(p: number, box: Box): Point {
  const cell = box.size / 28;
  return { x: box.x + ((p % 28) + 0.5) * cell, y: box.y + (Math.floor(p / 28) + 0.5) * cell };
}

// count circles spread evenly between top and bottom, each centred in its slot. Discs wider than
// their slot (r > pitch / 2) are pulled in so the first and last still fit between top and bottom.
export function columnYs(count: number, top: number, bottom: number, r = 0): number[] {
  const pitch = (bottom - top) / count;
  if (r <= pitch / 2 || count < 2) return Array.from({ length: count }, (_, k) => top + (k + 0.5) * pitch);
  const step = (bottom - top - 2 * r) / (count - 1);
  return Array.from({ length: count }, (_, k) => top + r + k * step);
}

export function radiusFor(pitch: number, min: number, max: number): number {
  return clamp(0.4 * pitch, min, max);
}

// Picture at the left, then layer 1, layer 2 and the outputs at even spacing, bars at the right.
// Layer 1 is a staggered double column (neurons alternate left and right of its centre), so each
// of its 128 neurons gets room to be a visible disc while staying in top-to-bottom order.
export function layoutDiagram(width: number, height: number): Layout {
  const top = 10;
  const bottom = height - 24; // room for the "cut-off" caption
  const size = clamp(Math.round(0.17 * width), 56, 112);
  const outR = radiusFor((bottom - top) / 10, 8, 11);
  const barWidth = clamp(0.12 * width, 40, 80);
  const barGap = 8;
  const outX = width - barWidth - barGap - outR;
  const spacing = (outX - size) / 3;
  const column = (x: number, count: number, min: number, max: number): Column => {
    const r = radiusFor((bottom - top) / count, min, max);
    return { x, xs: new Array(count).fill(x), ys: columnYs(count, top, bottom, r), r };
  };
  const l1x = size + spacing;
  const stagger = width < 500 ? 5 : 7;
  const pitch1 = (bottom - top) / 128;
  const r1 = radiusFor(2 * pitch1, 1.5, 4); // same-side neighbours are two slots apart
  const l1: Column = {
    x: l1x,
    xs: Array.from({ length: 128 }, (_, k) => l1x + (k % 2 === 0 ? -stagger / 2 : stagger / 2)),
    ys: columnYs(128, top, bottom, r1),
    r: r1,
  };
  return {
    width,
    height,
    top,
    bottom,
    input: { x: 0, y: (top + bottom) / 2 - size / 2, size },
    l1,
    l2: column(size + 2 * spacing, 64, 2.5, 6),
    out: column(outX, 10, 8, 11),
    bars: { x: outX + outR + barGap, width: barWidth },
    labelPx: Math.max(11, Math.round(outR * 1.1)),
    cutLabelY: height - 6,
  };
}

// The wave's six stages, left to right: picture->L1 lines, L1 circles, L1->L2 lines, L2 circles,
// L2->output lines, outputs. Each eases from 0 to 1, starting a little after the one before.
export function waveProgress(t: number, total: number): number[] {
  return Array.from({ length: 6 }, (_, s) => clamp((t - s * 0.15 * total) / (0.25 * total), 0, 1));
}

const r3 = (n: number) => Math.round(n * 1000) / 1000;
export function lineStyle(strength: number, maxWidth = 2, maxAlpha = 0.9): { width: number; alpha: number } {
  const s = clamp(strength, 0, 1);
  return { width: r3(0.5 + (maxWidth - 0.5) * s), alpha: r3(0.08 + (maxAlpha - 0.08) * s) };
}

export function bucketOf(strength: number, n: number): number {
  return clamp(Math.floor(strength * n), 0, n - 1);
}

// ---- Drawing (canvas) ----

export type Links = { input: Link[]; hidden: Link[]; output: Link[] };
export type DiagramState = {
  pixels: Float32Array | null; // the 28x28 picture the network gets
  h1: Float32Array | null;
  h2: Float32Array | null;
  probs: Float32Array | null;
  winner: number | null; // the answer when sure
  threshold: number;
  links: Links | null; // signal lines, or null for a blank pad
  idle: Links; // the faint mesh of the largest weights, shown on a blank pad
};

type Colours = Record<"pane" | "edge" | "ink" | "muted" | "glow" | "doubt", string>;
const BUCKETS = 8;
const WAVE_MS = 600;
const ALL_DONE = [1, 1, 1, 1, 1, 1];

function readColours(): Colours {
  const css = getComputedStyle(document.documentElement);
  const get = (name: string) => css.getPropertyValue(`--${name}`).trim();
  return { pane: get("pane"), edge: get("edge"), ink: get("ink"), muted: get("muted"), glow: get("glow"), doubt: get("doubt") };
}

function strokeLinks(
  ctx: CanvasRenderingContext2D,
  links: Link[],
  from: (i: number) => Point,
  to: (i: number) => Point,
  colour: string,
  fade: number,
  maxWidth = 2,
  maxAlpha = 0.9,
) {
  if (fade <= 0 || links.length === 0) return;
  const buckets: Link[][] = Array.from({ length: BUCKETS }, () => []);
  for (const l of links) buckets[bucketOf(l.strength, BUCKETS)].push(l);
  ctx.strokeStyle = colour;
  buckets.forEach((group, b) => {
    if (group.length === 0) return;
    const { width, alpha } = lineStyle((b + 0.5) / BUCKETS, maxWidth, maxAlpha);
    ctx.lineWidth = width;
    ctx.globalAlpha = alpha * fade;
    ctx.beginPath();
    for (const l of group) {
      const a = from(l.from);
      const z = to(l.to);
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(z.x, z.y);
    }
    ctx.stroke();
  });
  ctx.globalAlpha = 1;
}

// Off circles: --pane inside an --edge ring (opaque, so lines pass behind). On: --glow at the given
// level, with a soft halo above 0.6. `special` (if any) is filled with specialColour instead.
function drawColumn(
  ctx: CanvasRenderingContext2D,
  { xs, ys, r }: Column,
  levels: number[],
  c: Colours,
  special: number | null = null,
  specialColour = c.glow,
) {
  ctx.beginPath();
  ys.forEach((y, k) => {
    ctx.moveTo(xs[k] + r, y);
    ctx.arc(xs[k], y, r, 0, Math.PI * 2);
  });
  ctx.fillStyle = c.pane;
  ctx.fill();
  ctx.lineWidth = r < 3 ? 0.75 : 1;
  ctx.strokeStyle = c.edge;
  ctx.stroke();
  ys.forEach((y, k) => {
    const a = levels[k] ?? 0;
    if (a < 0.02) return;
    const colour = k === special ? specialColour : c.glow;
    ctx.fillStyle = colour;
    if (a > 0.6) {
      ctx.globalAlpha = 0.22 * a;
      ctx.beginPath();
      ctx.arc(xs[k], y, r * 2.4, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = a;
    ctx.beginPath();
    ctx.arc(xs[k], y, r, 0, Math.PI * 2);
    ctx.fill();
  });
  ctx.globalAlpha = 1;
}

function argmax(xs: Float32Array): number {
  let best = 0;
  for (let i = 1; i < xs.length; i++) if (xs[i] > xs[best]) best = i;
  return best;
}

export function drawDiagram(ctx: CanvasRenderingContext2D, l: Layout, s: DiagramState, p: number[], c: Colours, picture: HTMLCanvasElement) {
  ctx.clearRect(0, 0, l.width, l.height);

  // The picture.
  const { input } = l;
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(picture, input.x, input.y, input.size, input.size);
  ctx.lineWidth = 1;
  ctx.strokeStyle = c.edge;
  ctx.strokeRect(input.x + 0.5, input.y + 0.5, input.size - 1, input.size - 1);

  // Connections, behind the circles.
  const px = (i: number) => pixelPoint(i, input);
  const at = (col: Column) => (i: number) => ({ x: col.xs[i], y: col.ys[i] });
  if (!s.links) {
    ctx.strokeStyle = c.edge;
    ctx.lineWidth = 0.5;
    ctx.globalAlpha = 0.45;
    ctx.beginPath();
    const mesh = (links: Link[], from: (i: number) => Point, to: (i: number) => Point) => {
      for (const k of links) {
        const a = from(k.from);
        const z = to(k.to);
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(z.x, z.y);
      }
    };
    mesh(s.idle.input, px, at(l.l1));
    mesh(s.idle.hidden, at(l.l1), at(l.l2));
    mesh(s.idle.output, at(l.l2), at(l.out));
    ctx.stroke();
    ctx.globalAlpha = 1;
  } else {
    // The picture's fan is the lightest pair: it starts from a small picture, so it bunches up.
    strokeLinks(ctx, s.links.input, px, at(l.l1), c.glow, p[0], 1.2, 0.45);
    strokeLinks(ctx, s.links.hidden, at(l.l1), at(l.l2), c.glow, p[2]);
    strokeLinks(ctx, s.links.output, at(l.l2), at(l.out), c.glow, p[4]);
  }

  // Hidden layers.
  const lit = (values: Float32Array | null, fade: number) => (values ? brightness(values).map((v) => v * fade) : []);
  drawColumn(ctx, l.l1, lit(s.h1, p[1]), c);
  drawColumn(ctx, l.l2, lit(s.h2, p[3]), c);

  // Outputs: circles with their digit, bars, and the cut-off.
  const top = s.probs ? argmax(s.probs) : null;
  const unsureTop = s.probs && s.winner === null ? top : null;
  drawColumn(ctx, l.out, lit(s.probs, p[5]), c, unsureTop, c.doubt);
  ctx.font = `${l.labelPx}px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillStyle = c.ink;
  l.out.ys.forEach((y, d) => ctx.fillText(String(d), l.out.x, y + 0.5));

  const { bars } = l;
  l.out.ys.forEach((y, d) => {
    ctx.fillStyle = c.edge;
    ctx.fillRect(bars.x, y - 1.5, bars.width, 3);
    const prob = s.probs ? s.probs[d] * p[5] : 0;
    if (prob <= 0) return;
    const chosen = d === s.winner;
    const doubtful = d === unsureTop;
    ctx.fillStyle = chosen ? c.glow : doubtful ? c.doubt : c.muted;
    ctx.globalAlpha = chosen || doubtful ? 1 : 0.45;
    ctx.fillRect(bars.x, y - 1.5, bars.width * prob, 3);
    ctx.globalAlpha = 1;
  });
  const cutX = Math.round(bars.x + s.threshold * bars.width) + 0.5;
  ctx.strokeStyle = c.doubt;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(cutX, l.out.ys[0] - 8);
  ctx.lineTo(cutX, l.out.ys[9] + 8);
  ctx.stroke();
  ctx.font = `11px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif`;
  ctx.fillStyle = c.doubt;
  ctx.textAlign = "center";
  ctx.textBaseline = "alphabetic";
  ctx.fillText("cut-off", clamp(cutX, bars.x + 18, l.width - 18), l.cutLabelY);
}

// Owns the canvas: sizing for the screen's pixel density, caption positions, and the wave.
export function createDiagram(canvas: HTMLCanvasElement, captions: HTMLElement[]) {
  const ctx = canvas.getContext("2d")!;
  const picture = document.createElement("canvas");
  picture.width = 28;
  picture.height = 28;
  const pctx = picture.getContext("2d")!;
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
  let colours = readColours();
  let layout: Layout | null = null;
  let state: DiagramState | null = null;
  let progress = ALL_DONE;
  let shownPixels: Float32Array | null | undefined;
  let frame = 0;
  let pending: (() => void) | null = null;

  const paintPicture = (pixels: Float32Array | null) => {
    if (pixels === shownPixels) return;
    shownPixels = pixels;
    const image = pctx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) image.data.set([...inkRGB(pixels ? pixels[i] : 0), 255], i * 4);
    pctx.putImageData(image, 0, 0);
  };

  const paint = () => {
    if (!layout || !state) return;
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    paintPicture(state.pixels);
    drawDiagram(ctx, layout, state, progress, colours, picture);
  };

  const placeCaptions = (l: Layout) => {
    const spacing = l.l2.x - l.l1.x;
    for (const el of captions) {
      const col = el.dataset.col;
      const x = col === "input" ? l.input.x : col === "l1" ? l.l1.x : col === "l2" ? l.l2.x : l.out.x - l.out.r;
      el.style.left = `${x}px`;
      el.style.maxWidth = `${col === "input" || col === "out" ? spacing + 24 : spacing - 8}px`;
    }
    // Narrow screens wrap the captions; make room for the tallest.
    const strip = captions[0]?.parentElement;
    if (strip) strip.style.height = `${Math.max(...captions.map((el) => el.offsetHeight)) + 8}px`;
  };

  // Re-raster when the canvas's CSS size or the screen's pixel density changes (browser zoom, or
  // moving the window to another monitor). Only the container is observed, and only a change in
  // the canvas's own size or density relays out, so the caption strip growing cannot loop.
  let size = "";
  const relayout = () => {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    const dpr = window.devicePixelRatio || 1;
    if (!w || !h || `${w}x${h}@${dpr}` === size) return;
    size = `${w}x${h}@${dpr}`;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    colours = readColours();
    layout = layoutDiagram(w, h);
    placeCaptions(layout);
    paint();
  };
  new ResizeObserver(relayout).observe(canvas.parentElement!);
  // A media query for the current density fires once when it stops matching; then watch the new one.
  const watchDensity = () => {
    window
      .matchMedia(`(resolution: ${window.devicePixelRatio || 1}dppx)`)
      .addEventListener("change", () => {
        relayout();
        watchDensity();
      }, { once: true });
  };
  watchDensity();

  return {
    // Draw a new state: straight away, or as a wave from left to right. onOutputs runs when the
    // wave reaches the outputs (straight away when there is no wave). A new call cancels a wave.
    // Returns true when a wave is playing (onOutputs has not run yet).
    show(next: DiagramState, wave: boolean, onOutputs: () => void): boolean {
      if (frame) cancelAnimationFrame(frame);
      frame = 0;
      pending = null;
      state = next;
      if (!wave || reduce.matches) {
        progress = ALL_DONE;
        paint();
        onOutputs();
        return false;
      }
      pending = onOutputs;
      const start = performance.now();
      const tick = () => {
        const t = performance.now() - start;
        progress = waveProgress(t, WAVE_MS);
        paint();
        if (pending && progress[5] > 0) {
          pending();
          pending = null;
        }
        frame = t < WAVE_MS ? requestAnimationFrame(tick) : 0;
      };
      tick();
      return true;
    },
  };
}
