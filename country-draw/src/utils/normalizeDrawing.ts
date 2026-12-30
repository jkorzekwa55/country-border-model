const SIZE = 224;   // the model's input size
const FILL = 0.85;  // the drawing's longest side fills 85% of the image

export function normalizeDrawing(source: HTMLCanvasElement): HTMLCanvasElement | null {
  const ctx = source.getContext('2d');
  if (!ctx) return null;
  const { width, height } = source;
  const { data } = ctx.getImageData(0, 0, width, height);

  // Find the edges of the drawing
  let left = width, top = height, right = -1, bottom = -1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (data[(y * width + x) * 4] < 200) { // dark pixel = drawn line
        left = Math.min(left, x);
        right = Math.max(right, x);
        top = Math.min(top, y);
        bottom = Math.max(bottom, y);
      }
    }
  }
  if (right < 0) return null; // nothing drawn

  // One scale for both directions, so the shape isn't stretched
  const w = right - left + 1;
  const h = bottom - top + 1;
  const scale = (SIZE * FILL) / Math.max(w, h);

  const out = document.createElement('canvas');
  out.width = SIZE;
  out.height = SIZE;
  const outCtx = out.getContext('2d');
  if (!outCtx) return null;
  outCtx.fillStyle = 'white';
  outCtx.fillRect(0, 0, SIZE, SIZE);
  outCtx.imageSmoothingQuality = 'high';
  outCtx.drawImage(
    source, left, top, w, h,
    (SIZE - w * scale) / 2, (SIZE - h * scale) / 2, w * scale, h * scale,
  );
  return out;
}