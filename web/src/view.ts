// Pure helpers and renderers for the page. Nothing here touches the network or the pad.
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

// The ten chances as a plain list for screen readers (the diagram draws the bars).
export function buildBars(list: HTMLElement): void {
  list.replaceChildren(...Array.from({ length: 10 }, () => document.createElement("li")));
}

export function renderBars(list: HTMLElement, probs: Float32Array | null): void {
  Array.from(list.children).forEach((li, d) => {
    li.textContent = `${d}: ${probs ? Math.round(probs[d] * 100) : 0}%`;
  });
}
