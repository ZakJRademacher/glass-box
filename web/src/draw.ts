// The drawing pad: a 280x280 canvas, white strokes on dark slate, pointer events for mouse, pen and touch.
export const PAD_SIZE = 280;

// The pad's slate background, #1E2930. Ink is read back from the red channel relative to it.
const BG: [number, number, number] = [0x1e, 0x29, 0x30];
const PAD_BG = "#1E2930";

// The canvas colour for an ink amount 0..1: slate at 0, white at 1.
export function inkRGB(v: number): [number, number, number] {
  return BG.map((c) => Math.round(c + v * (255 - c))) as [number, number, number];
}

// The ink amount 0..1 for a pixel's red channel (the inverse of inkRGB).
export function inkFromRed(r: number): number {
  return Math.min(1, Math.max(0, (r - BG[0]) / (255 - BG[0])));
}

// Draw only with the primary pointer and the left button: a second finger or a right click is ignored.
export function acceptsPointer(e: { isPrimary?: boolean; button?: number }): boolean {
  return e.isPrimary !== false && (e.button ?? 0) === 0;
}

export type Pad = {
  clear(): void;
  // Replace the drawing with a small side x side ink image (0..1 per pixel), scaled up smoothly.
  paint(pixels: Float32Array, side: number): void;
};

// onChange gets the ink and whether the change is finished (a lifted pointer, Clear or paint)
// or still in progress (a frame mid-stroke).
export function createPad(
  canvas: HTMLCanvasElement,
  onChange: (ink: Float32Array, done: boolean) => void,
  onStart?: () => void,
): Pad {
  canvas.width = PAD_SIZE;
  canvas.height = PAD_SIZE;
  canvas.style.touchAction = "none";
  const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
  const reset = () => {
    ctx.fillStyle = PAD_BG;
    ctx.fillRect(0, 0, PAD_SIZE, PAD_SIZE);
  };
  reset();
  ctx.strokeStyle = "#fff";
  ctx.fillStyle = "#fff";
  ctx.lineWidth = 20;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  let last: { x: number; y: number } | null = null;
  let active = -1; // the pointer that is drawing
  let frame = 0;

  const point = (e: PointerEvent) => {
    const r = canvas.getBoundingClientRect();
    return {
      x: ((e.clientX - r.left) * PAD_SIZE) / r.width,
      y: ((e.clientY - r.top) * PAD_SIZE) / r.height,
    };
  };
  const read = () => {
    const data = ctx.getImageData(0, 0, PAD_SIZE, PAD_SIZE).data;
    const ink = new Float32Array(PAD_SIZE * PAD_SIZE);
    for (let i = 0; i < ink.length; i++) ink[i] = inkFromRed(data[i * 4]);
    return ink;
  };
  const schedule = () => {
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      onChange(read(), false);
    });
  };

  canvas.addEventListener("pointerdown", (e) => {
    if (last || !acceptsPointer(e)) return;
    e.preventDefault();
    active = e.pointerId;
    canvas.setPointerCapture(e.pointerId);
    onStart?.();
    last = point(e);
    ctx.fillStyle = "#fff"; // reset() leaves it slate
    ctx.beginPath();
    ctx.arc(last.x, last.y, ctx.lineWidth / 2, 0, Math.PI * 2);
    ctx.fill();
    schedule();
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!last || e.pointerId !== active) return;
    const p = point(e);
    ctx.beginPath();
    ctx.moveTo(last.x, last.y);
    ctx.lineTo(p.x, p.y);
    ctx.stroke();
    last = p;
    schedule();
  });
  const end = (e: PointerEvent) => {
    if (!last || e.pointerId !== active) return;
    last = null;
    active = -1;
    if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
    if (frame) {
      cancelAnimationFrame(frame);
      frame = 0;
    }
    onChange(read(), true);
  };
  canvas.addEventListener("pointerup", end);
  canvas.addEventListener("pointercancel", end);

  return {
    clear() {
      reset();
      onChange(read(), true);
    },
    paint(pixels, side) {
      const small = document.createElement("canvas");
      small.width = side;
      small.height = side;
      const sctx = small.getContext("2d")!;
      const image = sctx.createImageData(side, side);
      for (let i = 0; i < side * side; i++) {
        const [r, g, b] = inkRGB(pixels[i]);
        image.data.set([r, g, b, 255], i * 4);
      }
      sctx.putImageData(image, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(small, 0, 0, PAD_SIZE, PAD_SIZE);
      onChange(read(), true);
    },
  };
}
