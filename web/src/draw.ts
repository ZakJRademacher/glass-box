// The drawing pad: a 280x280 canvas, white strokes on black, pointer events for mouse, pen and touch.
export const PAD_SIZE = 280;

export function createPad(
  canvas: HTMLCanvasElement,
  onChange: (ink: Float32Array) => void,
): { clear(): void } {
  canvas.width = PAD_SIZE;
  canvas.height = PAD_SIZE;
  canvas.style.touchAction = "none";
  const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
  const reset = () => {
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, PAD_SIZE, PAD_SIZE);
  };
  reset();
  ctx.strokeStyle = "#fff";
  ctx.fillStyle = "#fff";
  ctx.lineWidth = 20;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  let last: { x: number; y: number } | null = null;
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
    for (let i = 0; i < ink.length; i++) ink[i] = data[i * 4] / 255;
    return ink;
  };
  const schedule = () => {
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      onChange(read());
    });
  };

  canvas.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    canvas.setPointerCapture(e.pointerId);
    last = point(e);
    ctx.fillStyle = "#fff"; // reset() leaves it black
    ctx.beginPath();
    ctx.arc(last.x, last.y, ctx.lineWidth / 2, 0, Math.PI * 2);
    ctx.fill();
    schedule();
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!last) return;
    const p = point(e);
    ctx.beginPath();
    ctx.moveTo(last.x, last.y);
    ctx.lineTo(p.x, p.y);
    ctx.stroke();
    last = p;
    schedule();
  });
  const end = (e: PointerEvent) => {
    if (!last) return;
    last = null;
    if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
    if (frame) {
      cancelAnimationFrame(frame);
      frame = 0;
    }
    onChange(read());
  };
  canvas.addEventListener("pointerup", end);
  canvas.addEventListener("pointercancel", end);

  return {
    clear() {
      reset();
      onChange(read());
    },
  };
}
