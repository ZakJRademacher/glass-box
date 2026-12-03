// The network's maths, redone in plain JavaScript. Mirrors glassbox/model.py.

export type Layer = { w: Float32Array; b: Float32Array; inSize: number; outSize: number };
export type Weights = [Layer, Layer, Layer];
export type Activations = { h1: Float32Array; h2: Float32Array; logits: Float32Array; probs: Float32Array };

// out[o] = bias[o] + sum_i w[o*inSize + i] * x[i]   (w is row-major [out][in])
function linear(layer: Layer, x: Float32Array, relu: boolean): Float32Array {
  const { w, b, inSize, outSize } = layer;
  const out = new Float32Array(outSize);
  for (let o = 0; o < outSize; o++) {
    let sum = b[o]; // plain JS number (float64) accumulator
    const row = o * inSize;
    for (let i = 0; i < inSize; i++) sum += w[row + i] * x[i];
    out[o] = relu && sum < 0 ? 0 : sum;
  }
  return out;
}

function softmax(logits: Float32Array): Float32Array {
  let max = -Infinity;
  for (const v of logits) if (v > max) max = v;
  const exps = Array.from(logits, (v) => Math.exp(v - max));
  const total = exps.reduce((a, b) => a + b, 0);
  return Float32Array.from(exps, (e) => e / total);
}

export function forward(weights: Weights, input: Float32Array): Activations {
  const h1 = linear(weights[0], input, true);
  const h2 = linear(weights[1], h1, true);
  const logits = linear(weights[2], h2, false);
  return { h1, h2, logits, probs: softmax(logits) };
}
