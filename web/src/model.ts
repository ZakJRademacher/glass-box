// Loading the manifest and weight snapshots written by the Python export.
import type { Layer, Weights } from "./net";

export type Manifest = {
  layers: { name: string; in: number; out: number }[];
  mean: number;
  std: number;
  threshold: number;
  snapshots: { step: number; file: string; digit_accuracy: number; threshold: number; junk_caught: number }[];
};

// Layout: little-endian float32; per layer, weight [out][in] row-major then bias [out].
export function parseSnapshot(buf: ArrayBuffer, manifest: Manifest): Weights {
  if (manifest.layers.length !== 3) {
    throw new Error(`Manifest has ${manifest.layers.length} layers but the network has 3`);
  }
  manifest.layers.forEach((l, i) => {
    const want = i === 0 ? 784 : manifest.layers[i - 1].out;
    if (l.in !== want) throw new Error(`Manifest layer ${l.name} takes ${l.in} inputs but should take ${want}`);
  });
  const total = manifest.layers.reduce((n, l) => n + l.in * l.out + l.out, 0);
  if (buf.byteLength !== total * 4) {
    throw new Error(`Snapshot is ${buf.byteLength} bytes but the manifest expects ${total * 4} bytes`);
  }
  const view = new DataView(buf);
  const floats = new Float32Array(total);
  for (let i = 0; i < total; i++) floats[i] = view.getFloat32(i * 4, true);
  let at = 0;
  const layers = manifest.layers.map((l): Layer => {
    const w = floats.slice(at, at + l.in * l.out);
    at += l.in * l.out;
    const b = floats.slice(at, at + l.out);
    at += l.out;
    return { w, b, inSize: l.in, outSize: l.out };
  });
  return [layers[0], layers[1], layers[2]];
}

export async function loadManifest(url: string): Promise<Manifest> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not load ${url} (${res.status})`);
  return (await res.json()) as Manifest;
}

const cache = new Map<string, Promise<Weights>>();

export function loadSnapshot(manifest: Manifest, index: number, baseUrl: string): Promise<Weights> {
  const snap = manifest.snapshots[index];
  if (!snap) return Promise.reject(new Error(`No snapshot at index ${index}`));
  const url = baseUrl.replace(/\/?$/, "/") + snap.file;
  let hit = cache.get(url);
  if (!hit) {
    hit = fetch(url).then(async (res) => {
      if (!res.ok) throw new Error(`Could not load ${url} (${res.status})`);
      return parseSnapshot(await res.arrayBuffer(), manifest);
    });
    hit.catch(() => cache.delete(url));
    cache.set(url, hit);
  }
  return hit;
}
