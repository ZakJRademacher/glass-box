// Pure helpers and renderers for the page. Nothing here touches the network or the pad.
import { inkRGB } from "./draw";
import type { Manifest } from "./model";
import type { Activations } from "./net";

export function verdict(probs: Float32Array, threshold: number): { label: number | null; confidence: number } {
  let best = 0;
  for (let i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;
  const confidence = probs[best];
  return { label: confidence < threshold ? null : best, confidence };
}

// 0..1 brightness per value, scaled by this layer's own max. All dark when nothing fires.
export function brightness(values: Float32Array): number[] {
  let max = 0;
  for (const v of values) if (v > max) max = v;
  return Array.from(values, (v) => (max > 0 && v > 0 ? v / max : 0));
}

export function percent(fraction: number): string {
  return `${(fraction * 100).toFixed(1)}%`;
}

export type Answer = {
  state: "empty" | "unsure" | "sure";
  big: string; // the large mark: a digit, "?" or a dash
  small: string; // the line under it
  chosen: number | null;
  said: string; // the full sentence for screen readers
};

export function messageFor(result: Activations | null, threshold: number): Answer {
  if (!result) {
    const small = "Draw a digit from 0 to 9.";
    return { state: "empty", big: "–", small, chosen: null, said: small };
  }
  const v = verdict(result.probs, threshold);
  if (v.label === null) {
    const small = "Not sure. That doesn’t look like a digit.";
    return { state: "unsure", big: "?", small, chosen: null, said: small };
  }
  const sure = `${Math.round(v.confidence * 100)}% sure`;
  return { state: "sure", big: String(v.label), small: sure, chosen: v.label, said: `It reads ${v.label}, ${sure}.` };
}

// The short answer shown beside the pad's buttons on narrow screens.
export function compactText(m: Answer): { mark: string; note: string } {
  if (m.state === "sure") return { mark: m.big, note: m.small };
  if (m.state === "unsure") return { mark: "?", note: "Not sure" };
  return { mark: "", note: "Draw a digit" };
}

export function trainingText(
  snap: Manifest["snapshots"][number],
  lastStep: number,
): { step: string; digits: string; junk: string } {
  return {
    step: `Step ${snap.step.toLocaleString("en-US")} of ${lastStep.toLocaleString("en-US")}`,
    digits: `${percent(snap.digit_accuracy)} of digits read correctly`,
    junk: `${percent(snap.junk_caught)} of new scribbles caught`,
  };
}

function context2d(canvas: HTMLCanvasElement): CanvasRenderingContext2D {
  return canvas.getContext("2d")!;
}

// The 28x28 image the network gets, in the pad's colours, one canvas pixel per input pixel.
export function drawPixels(canvas: HTMLCanvasElement, pixels: Float32Array | null): void {
  const n = 28;
  canvas.width = n;
  canvas.height = n;
  const ctx = context2d(canvas);
  const image = ctx.createImageData(n, n);
  for (let i = 0; i < n * n; i++) {
    const [r, g, b] = inkRGB(pixels ? pixels[i] : 0);
    image.data.set([r, g, b, 255], i * 4);
  }
  ctx.putImageData(image, 0, 0);
}

// One span per neuron; the grid is sized to its own count, so it looks the same empty or full.
export function buildDots(grid: HTMLElement, count: number): HTMLElement[] {
  grid.replaceChildren();
  const dots: HTMLElement[] = [];
  for (let i = 0; i < count; i++) {
    const dot = document.createElement("span");
    dot.className = "dot";
    grid.appendChild(dot);
    dots.push(dot);
  }
  return dots;
}

// Fill each dot with amber at its brightness; the brightest also glow.
export function paintDots(dots: HTMLElement[], values: Float32Array | null): void {
  const b = values ? brightness(values) : [];
  dots.forEach((dot, i) => {
    const a = b[i] ?? 0;
    dot.style.setProperty("--a", a.toFixed(3));
    dot.classList.toggle("hot", a > 0.6);
  });
}

export function buildBars(list: HTMLElement): void {
  list.replaceChildren();
  for (let d = 0; d < 10; d++) {
    const li = document.createElement("li");
    const digit = document.createElement("span");
    digit.className = "digit";
    digit.textContent = String(d);
    const track = document.createElement("span");
    track.className = "track";
    const fill = document.createElement("span");
    fill.className = "fill";
    track.appendChild(fill);
    li.append(digit, track);
    list.appendChild(li);
  }
}

// Bar widths per digit, the winner lit, and the cut-off line's position (--cut on the list's
// holder, which draws the line and its label).
export function renderBars(list: HTMLElement, probs: Float32Array | null, threshold: number, chosen: number | null): void {
  (list.parentElement ?? list).style.setProperty("--cut", threshold.toFixed(4));
  const rows = list.children;
  for (let d = 0; d < 10; d++) {
    const row = rows[d] as HTMLElement;
    const p = probs ? probs[d] : 0;
    (row.querySelector(".fill") as HTMLElement).style.width = `${p * 100}%`;
    row.classList.toggle("chosen", chosen === d);
    row.setAttribute("aria-label", `${d}: ${(p * 100).toFixed(0)}%`);
  }
}
