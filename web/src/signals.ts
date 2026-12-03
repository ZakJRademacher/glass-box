// The signal lines: which neurons pushed the network towards its answer, drawn as curves.
import type { Activations, Weights } from "./net";

export type Contribution = { index: number; value: number };
export type Signal = {
  outputs: { j: number; strength: number }[]; // second-layer neuron j -> answer
  links: { i: number; j: number; strength: number }[]; // first-layer neuron i -> second-layer neuron j
};
type Point = { x: number; y: number };

// The k largest positive terms w[row][i] * acts[i] (w row-major [out][in]), biggest first.
export function topContributions(w: Float32Array, inSize: number, row: number, acts: Float32Array, k: number): Contribution[] {
  const out: Contribution[] = [];
  for (let i = 0; i < inSize; i++) {
    const value = w[row * inSize + i] * acts[i];
    if (value > 0) out.push({ index: i, value });
  }
  out.sort((a, b) => b.value - a.value || a.index - b.index);
  return out.slice(0, k);
}

// For the winning class: its top second-layer helpers, and for each of those its top first-layer helpers.
// Strengths are relative to the largest term in the same group, so each group's strongest line is 1.
export function traceSignal(weights: Weights, acts: Activations, winner: number, k2 = 6, k1 = 3): Signal {
  const [, l2, l3] = weights;
  const top2 = topContributions(l3.w, l3.inSize, winner, acts.h2, k2);
  const raw = top2.flatMap(({ index: j }) =>
    topContributions(l2.w, l2.inSize, j, acts.h1, k1).map(({ index: i, value }) => ({ i, j, value })),
  );
  const max2 = top2.length ? top2[0].value : 1;
  const max1 = raw.reduce((m, l) => Math.max(m, l.value), 0) || 1;
  return {
    outputs: top2.map(({ index, value }) => ({ j: index, strength: value / max2 })),
    links: raw.map(({ i, j, value }) => ({ i, j, strength: value / max1 })),
  };
}

const r1 = (n: number) => Math.round(n * 10) / 10;

// A cubic curve that leaves a and arrives at b along the flow: sideways in a row, downwards in a column.
export function curvePath(a: Point, b: Point, horizontal: boolean): string {
  const [ax, ay, bx, by] = [r1(a.x), r1(a.y), r1(b.x), r1(b.y)];
  if (horizontal) {
    const mx = r1((a.x + b.x) / 2);
    return `M${ax} ${ay} C${mx} ${ay} ${mx} ${by} ${bx} ${by}`;
  }
  const my = r1((a.y + b.y) / 2);
  return `M${ax} ${ay} C${ax} ${my} ${bx} ${my} ${bx} ${by}`;
}

export function strokeFor(strength: number): { width: number; opacity: number } {
  const s = Math.min(1, Math.max(0, strength));
  return { width: Math.round((0.75 + 2 * s) * 1000) / 1000, opacity: Math.round((0.18 + 0.67 * s) * 1000) / 1000 };
}

// The stages sit side by side (desktop) when the next one starts to the right of this one.
export function isRowLayout(a: { right: number }, b: { left: number }): boolean {
  return b.left >= a.right - 1;
}

// ---- Drawing (DOM) ----

const SVG = "http://www.w3.org/2000/svg";

export type SignalScene = {
  svg: SVGSVGElement; // absolutely positioned over `pane`, under the stages
  pane: HTMLElement;
  l1: HTMLElement[]; // first-layer dots
  l2: HTMLElement[]; // second-layer dots
  answer: HTMLElement; // the big numeral
};

// Draws (or clears, when signal is null) the lines. Paths are reused by key, so only lines that
// newly appear fade in; the rest just move.
export function drawSignals(scene: SignalScene, signal: Signal | null): void {
  const { svg, pane, l1, l2, answer } = scene;
  const box = pane.getBoundingClientRect();
  svg.setAttribute("width", String(pane.clientWidth));
  svg.setAttribute("height", String(pane.clientHeight));
  const ox = box.left + pane.clientLeft;
  const oy = box.top + pane.clientTop;
  const centre = (el: HTMLElement): Point => {
    const r = el.getBoundingClientRect();
    return { x: r.left + r.width / 2 - ox, y: r.top + r.height / 2 - oy };
  };

  const wanted = new Map<string, { d: string; strength: number }>();
  if (signal) {
    const l1Box = l1[0].parentElement!.getBoundingClientRect();
    const l2Box = l2[0].parentElement!.getBoundingClientRect();
    const a = answer.getBoundingClientRect();
    const firstRow = isRowLayout(l1Box, l2Box);
    const secondRow = isRowLayout(l2Box, a);
    const gap = 10;
    const end: Point = secondRow
      ? { x: a.left - gap - ox, y: a.top + a.height / 2 - oy }
      : { x: a.left + a.width / 2 - ox, y: a.top - gap - oy };
    for (const o of signal.outputs)
      wanted.set(`o${o.j}`, { d: curvePath(centre(l2[o.j]), end, secondRow), strength: o.strength });
    for (const l of signal.links)
      wanted.set(`l${l.i}-${l.j}`, { d: curvePath(centre(l1[l.i]), centre(l2[l.j]), firstRow), strength: l.strength });
  }

  for (const path of Array.from(svg.querySelectorAll<SVGPathElement>("path[data-key]")))
    if (!wanted.has(path.dataset.key!)) path.remove();
  for (const [key, { d, strength }] of wanted) {
    let path = svg.querySelector<SVGPathElement>(`path[data-key="${key}"]`);
    if (!path) {
      path = document.createElementNS(SVG, "path");
      path.dataset.key = key;
      svg.appendChild(path);
    }
    const { width, opacity } = strokeFor(strength);
    path.setAttribute("d", d);
    path.setAttribute("stroke-width", String(width));
    path.setAttribute("stroke-opacity", String(opacity));
  }
}
