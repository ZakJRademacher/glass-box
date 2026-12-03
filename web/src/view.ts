// Pure helpers and renderers for the page. Nothing here touches the network or the pad.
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

const ACCENT = "94, 200, 255";

function fit(canvas: HTMLCanvasElement): CanvasRenderingContext2D {
  return canvas.getContext("2d")!;
}

export function drawPixels(canvas: HTMLCanvasElement, pixels: Float32Array | null): void {
  const ctx = fit(canvas);
  const n = 28;
  const cell = canvas.width / n;
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  if (!pixels) return;
  for (let i = 0; i < pixels.length; i++) {
    const v = Math.round(pixels[i] * 255);
    ctx.fillStyle = `rgb(${v},${v},${v})`;
    ctx.fillRect((i % n) * cell, Math.floor(i / n) * cell, cell, cell);
  }
}

export function drawDots(canvas: HTMLCanvasElement, values: Float32Array | null, columns: number): void {
  const ctx = fit(canvas);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const count = values ? values.length : 0;
  const total = count || columns * Math.ceil((canvas.height / canvas.width) * columns);
  const rows = Math.ceil(total / columns);
  const cell = canvas.width / columns;
  const b = values ? brightness(values) : [];
  for (let i = 0; i < columns * rows; i++) {
    const x = (i % columns) * cell + cell / 2;
    const y = Math.floor(i / columns) * cell + cell / 2;
    ctx.beginPath();
    ctx.arc(x, y, cell * 0.36, 0, Math.PI * 2);
    ctx.fillStyle = `rgba(${ACCENT}, ${0.1 + 0.9 * (b[i] ?? 0)})`;
    ctx.fill();
  }
}

export function renderBars(
  list: HTMLElement,
  probs: Float32Array | null,
  threshold: number,
  chosen: number | null,
): void {
  const rows = list.children;
  for (let d = 0; d < 10; d++) {
    const row = rows[d] as HTMLElement;
    const p = probs ? probs[d] : 0;
    (row.querySelector(".fill") as HTMLElement).style.width = `${p * 100}%`;
    (row.querySelector(".cutoff") as HTMLElement).style.left = `${threshold * 100}%`;
    row.classList.toggle("chosen", chosen === d);
    row.setAttribute("aria-label", `${d}: ${(p * 100).toFixed(0)}%`);
  }
}

export function messageFor(
  result: Activations | null,
  threshold: number,
): { big: string; small: string; chosen: number | null } {
  if (!result) return { big: "Draw a digit", small: "", chosen: null };
  const v = verdict(result.probs, threshold);
  if (v.label === null) return { big: "I'm not sure", small: "", chosen: null };
  return { big: String(v.label), small: `${Math.round(v.confidence * 100)}% sure`, chosen: v.label };
}

export function compactText(m: { big: string; small: string; chosen: number | null }): string {
  return m.small ? `${m.big} · ${m.small}` : m.big;
}
