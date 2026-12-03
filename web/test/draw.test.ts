import { expect, test, vi } from "vitest";
import { acceptsPointer, createPad, inkFromRed, inkRGB } from "../src/draw";

// A hand-made canvas: just enough to record what colour a tap is filled with.
test("a tap after Clear is filled white, not black", () => {
  const ctx = {
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 0,
    lineCap: "",
    lineJoin: "",
    fillRect() {},
    beginPath() {},
    arc() {},
    fill: vi.fn(function (this: { fillStyle: string }) {
      fills.push(this.fillStyle);
    }),
    getImageData: () => ({ data: new Uint8ClampedArray(280 * 280 * 4) }),
  };
  const fills: string[] = [];
  const handlers: Record<string, (e: unknown) => void> = {};
  const canvas = {
    width: 0,
    height: 0,
    style: {} as Record<string, string>,
    getContext: () => ctx,
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 280, height: 280 }),
    addEventListener: (name: string, fn: (e: unknown) => void) => (handlers[name] = fn),
    setPointerCapture() {},
    hasPointerCapture: () => false,
    releasePointerCapture() {},
  };
  vi.stubGlobal("requestAnimationFrame", () => 1);
  vi.stubGlobal("cancelAnimationFrame", () => {});
  const pad = createPad(canvas as unknown as HTMLCanvasElement, () => {});
  pad.clear();
  handlers.pointerdown({ preventDefault() {}, pointerId: 1, clientX: 50, clientY: 50 });
  expect(fills).toEqual(["#fff"]);
  vi.unstubAllGlobals();
});

test("only the primary pointer and the left mouse button draw", () => {
  expect(acceptsPointer({ isPrimary: true, button: 0 })).toBe(true);
  expect(acceptsPointer({ isPrimary: false, button: 0 })).toBe(false); // a second finger
  expect(acceptsPointer({ isPrimary: true, button: 2 })).toBe(false); // right click
  expect(acceptsPointer({ isPrimary: true, button: 1 })).toBe(false); // middle click
});

test("ink colours on the slate pad read back as the ink amount", () => {
  expect(inkFromRed(inkRGB(0)[0])).toBe(0);
  expect(inkFromRed(inkRGB(1)[0])).toBe(1);
  expect(inkFromRed(inkRGB(0.5)[0])).toBeCloseTo(0.5, 2);
  expect(inkFromRed(0)).toBe(0); // darker than the pad is still no ink
  expect(inkRGB(1)).toEqual([255, 255, 255]);
});

test("a second finger does not break the stroke, and only lifting the first one ends it", () => {
  const strokes: number[] = [];
  const changes: boolean[] = [];
  const ctx = {
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 0,
    lineCap: "",
    lineJoin: "",
    fillRect() {},
    beginPath() {},
    arc() {},
    fill() {},
    moveTo() {},
    lineTo() {},
    stroke: () => strokes.push(1),
    getImageData: () => ({ data: new Uint8ClampedArray(280 * 280 * 4) }),
  };
  const handlers: Record<string, (e: unknown) => void> = {};
  const canvas = {
    width: 0,
    height: 0,
    style: {} as Record<string, string>,
    getContext: () => ctx,
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 280, height: 280 }),
    addEventListener: (name: string, fn: (e: unknown) => void) => (handlers[name] = fn),
    setPointerCapture() {},
    hasPointerCapture: () => false,
    releasePointerCapture() {},
  };
  vi.stubGlobal("requestAnimationFrame", () => 1);
  vi.stubGlobal("cancelAnimationFrame", () => {});
  createPad(canvas as unknown as HTMLCanvasElement, (_ink, done) => changes.push(done));
  const ev = (pointerId: number, isPrimary: boolean, x: number) => ({
    preventDefault() {},
    pointerId,
    isPrimary,
    button: 0,
    clientX: x,
    clientY: 50,
  });
  handlers.pointerdown(ev(1, true, 50));
  handlers.pointerdown(ev(2, false, 200)); // second finger lands: ignored
  handlers.pointermove(ev(2, false, 210)); // and its moves draw nothing
  handlers.pointerup(ev(2, false, 210)); // lifting it does not end the stroke
  handlers.pointermove(ev(1, true, 60)); // the first finger keeps drawing
  expect(strokes).toHaveLength(1);
  expect(changes).toEqual([]);
  handlers.pointerup(ev(1, true, 60));
  expect(changes).toEqual([true]); // the stroke is finished once, on the first finger's lift
  vi.unstubAllGlobals();
});

test("paint scales a small example smoothly onto the whole pad and reports a finished change", () => {
  const calls: unknown[][] = [];
  const ctx = {
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 0,
    lineCap: "",
    lineJoin: "",
    imageSmoothingEnabled: false,
    imageSmoothingQuality: "low",
    fillRect() {},
    drawImage(...args: unknown[]) {
      calls.push([...args, this.imageSmoothingEnabled, this.imageSmoothingQuality]);
    },
    getImageData: () => ({ data: new Uint8ClampedArray(280 * 280 * 4) }),
  };
  let put: Uint8ClampedArray | null = null;
  const small = {
    width: 0,
    height: 0,
    getContext: () => ({
      createImageData: (w: number, h: number) => ({ data: new Uint8ClampedArray(w * h * 4) }),
      putImageData: (img: { data: Uint8ClampedArray }) => (put = img.data),
    }),
  };
  vi.stubGlobal("document", { createElement: () => small });
  const canvas = {
    width: 0,
    height: 0,
    style: {} as Record<string, string>,
    getContext: () => ctx,
    addEventListener() {},
  };
  const changes: boolean[] = [];
  const pad = createPad(canvas as unknown as HTMLCanvasElement, (_ink, done) => changes.push(done));
  pad.paint(Float32Array.from([1, 0, 0, 0]), 2);
  expect(small.width).toBe(2);
  expect(Array.from(put!.slice(0, 8))).toEqual([...inkRGB(1), 255, ...inkRGB(0), 255]);
  expect(calls).toEqual([[small, 0, 0, 280, 280, true, "high"]]);
  expect(changes).toEqual([true]);
  vi.unstubAllGlobals();
});
