// Which connections to draw: the signal on a connection is weight x the sending neuron's activation.
// Weights are row-major [out][in]. All selections use a bounded heap, never a full sort.
import type { Layer } from "./net";

export type Contribution = { index: number; value: number };
// A connection from a neuron (or pixel) in the sending layer to one in the receiving layer.
// strength is 0..1, relative to the largest signal in the same layer pair.
export type Link = { from: number; to: number; strength: number };

// Indices of the k largest positive scores, biggest first (ties to the lower index).
export function topK(n: number, score: (i: number) => number, k: number): number[] {
  if (k <= 0) return [];
  // Min-heap of [score, index] holding the best k so far; the root is the weakest of them.
  const hs: number[] = [];
  const hi: number[] = [];
  const weaker = (a: number, b: number) => hs[a] < hs[b] || (hs[a] === hs[b] && hi[a] > hi[b]);
  const swap = (a: number, b: number) => {
    [hs[a], hs[b]] = [hs[b], hs[a]];
    [hi[a], hi[b]] = [hi[b], hi[a]];
  };
  const down = (at: number) => {
    for (;;) {
      const l = 2 * at + 1;
      const r = l + 1;
      let m = at;
      if (l < hs.length && weaker(l, m)) m = l;
      if (r < hs.length && weaker(r, m)) m = r;
      if (m === at) return;
      swap(at, m);
      at = m;
    }
  };
  for (let i = 0; i < n; i++) {
    const s = score(i);
    if (!(s > 0)) continue;
    if (hs.length < k) {
      hs.push(s);
      hi.push(i);
      for (let at = hs.length - 1; at > 0; ) {
        const up = (at - 1) >> 1;
        if (!weaker(at, up)) break;
        swap(at, up);
        at = up;
      }
    } else if (s > hs[0]) {
      hs[0] = s;
      hi[0] = i;
      down(0);
    }
  }
  return hi
    .map((index, k2) => ({ index, s: hs[k2] }))
    .sort((a, b) => b.s - a.s || a.index - b.index)
    .map((e) => e.index);
}

// The k largest positive terms w[row][i] * acts[i], biggest first.
export function topContributions(w: Float32Array, inSize: number, row: number, acts: Float32Array, k: number): Contribution[] {
  const at = row * inSize;
  return topK(inSize, (i) => w[at + i] * acts[i], k).map((index) => ({ index, value: w[at + index] * acts[index] }));
}

function normalise(raw: { from: number; to: number; value: number }[]): Link[] {
  const max = raw.reduce((m, l) => Math.max(m, l.value), 0) || 1;
  return raw.map(({ from, to, value }) => ({ from, to, strength: value / max }));
}

// The idle mesh: the k largest |w| in a layer pair, so the structure shows before anything is drawn.
export function largestWeights(layer: Layer, k: number): Link[] {
  const { w, inSize } = layer;
  const raw = topK(w.length, (n) => Math.abs(w[n]), k).map((n) => ({
    from: n % inSize,
    to: Math.floor(n / inSize),
    value: Math.abs(w[n]),
  }));
  return normalise(raw);
}

// Picture -> first layer: for the most active first-layer neurons, their strongest pixels.
// The signal from a pixel is w1[i][p] x its ink (0..1), measured against a blank pad, so lines
// only ever start at ink.
export function inputLinks(w1: Layer, ink: Float32Array, h1: Float32Array, neurons = 40, perNeuron = 3): Link[] {
  const raw = topK(h1.length, (i) => h1[i], neurons).flatMap((i) =>
    topContributions(w1.w, w1.inSize, i, ink, perNeuron).map(({ index, value }) => ({ from: index, to: i, value })),
  );
  return normalise(raw);
}

// First layer -> second layer: the k largest positive w2[j][i] x h1[i] terms of the whole pair.
export function hiddenLinks(w2: Layer, h1: Float32Array, k = 300): Link[] {
  const { w, inSize } = w2;
  const raw = topK(w.length, (n) => w[n] * h1[n % inSize], k).map((n) => ({
    from: n % inSize,
    to: Math.floor(n / inSize),
    value: w[n] * h1[n % inSize],
  }));
  return normalise(raw);
}

const DIMMED = 0.35;

// Second layer -> outputs: every positive term. With a winner, its lines scale to its own largest
// term (so they read clearly) and every other line is dimmed.
export function outputLinks(w3: Layer, h2: Float32Array, winner: number | null): Link[] {
  const { w, inSize, outSize } = w3;
  const raw: { from: number; to: number; value: number }[] = [];
  for (let c = 0; c < outSize; c++)
    for (let j = 0; j < inSize; j++) {
      const value = w[c * inSize + j] * h2[j];
      if (value > 0) raw.push({ from: j, to: c, value });
    }
  if (winner === null) return normalise(raw);
  const maxAll = raw.reduce((m, l) => Math.max(m, l.value), 0) || 1;
  const maxWin = raw.reduce((m, l) => (l.to === winner ? Math.max(m, l.value) : m), 0) || 1;
  return raw.map(({ from, to, value }) => ({
    from,
    to,
    strength: to === winner ? value / maxWin : DIMMED * (value / maxAll),
  }));
}
