import { expect, test, vi } from "vitest";
import { createPad } from "../src/draw";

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
