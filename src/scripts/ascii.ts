/**
 * The ASCII layer, kept to two places on purpose:
 *
 * 1. The home portrait ([data-ascii-portrait]): the photo redrawn as dense
 *    characters. Pointing at it opens a lens onto the real photo. Nothing moves
 *    on its own; the lens only follows the visitor's pointer.
 * 2. The footer wordmark (canvas.dot-band): the first name set in still dots.
 *
 * The real <img> stays in the page, so screen readers, no-JS and print get the photo.
 */

// Dark to light. Dense characters carry the shadows; the last is a space.
const RAMP = '$@B%8&WM#*oahkbdpqwmZO0QLCJUYXzcvunxrjft/\\|()1{}[]?-_+~<>i!lI;:,"^`\'. ';

const css = (name: string, fallback: string) =>
  getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;

/* ---------- the portrait ---------- */

interface Portrait {
  figure: HTMLElement;
  img: HTMLImageElement;
  canvas: HTMLCanvasElement;
  art: HTMLCanvasElement; // the characters, drawn once per size and theme
  pointer: { x: number; y: number } | null;
}

/** Brightness per cell, contrast-stretched so the face reads at any light. */
function sampleCells(img: HTMLImageElement, cols: number, rows: number, box: number): Float32Array | null {
  const off = document.createElement('canvas');
  off.width = cols;
  off.height = rows;
  const ctx = off.getContext('2d', { willReadFrequently: true });
  if (!ctx) return null;
  // object-fit: cover, centred; box is the drawn area's width / height
  const ratio = img.naturalWidth / img.naturalHeight;
  let sw = img.naturalWidth;
  let sh = img.naturalHeight;
  if (ratio > box) sw = sh * box;
  else sh = sw / box;
  try {
    ctx.drawImage(img, (img.naturalWidth - sw) / 2, (img.naturalHeight - sh) / 2, sw, sh, 0, 0, cols, rows);
    const data = ctx.getImageData(0, 0, cols, rows).data;
    const lum = new Float32Array(cols * rows);
    for (let i = 0; i < lum.length; i++) {
      lum[i] = (0.2126 * data[i * 4] + 0.7152 * data[i * 4 + 1] + 0.0722 * data[i * 4 + 2]) / 255;
    }
    // Stretch between the 2nd and 98th percentiles.
    const sorted = Float32Array.from(lum).sort();
    const lo = sorted[Math.floor(sorted.length * 0.02)];
    const hi = sorted[Math.floor(sorted.length * 0.98)];
    const span = Math.max(0.05, hi - lo);
    // A light unsharp mask, so edges of the face and hair hold together.
    const blurred = new Float32Array(lum.length);
    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < cols; x++) {
        let sum = 0;
        let n = 0;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const xx = x + dx;
            const yy = y + dy;
            if (xx < 0 || yy < 0 || xx >= cols || yy >= rows) continue;
            sum += lum[yy * cols + xx];
            n++;
          }
        }
        blurred[y * cols + x] = sum / n;
      }
    }
    for (let i = 0; i < lum.length; i++) {
      const sharp = lum[i] + (lum[i] - blurred[i]) * 0.8;
      lum[i] = Math.min(1, Math.max(0, (sharp - lo) / span)) ** 0.6;
    }
    return lum;
  } catch {
    return null; // unreadable picture: keep the photo
  }
}

function drawArt(p: Portrait) {
  const { img, canvas, art } = p;
  const width = img.clientWidth;
  const height = img.clientHeight;
  if (!width || !height) return false;
  const scale = Math.min(window.devicePixelRatio || 1, 2);
  for (const c of [canvas, art]) {
    c.width = Math.round(width * scale);
    c.height = Math.round(height * scale);
  }
  const fontSize = width < 340 ? 5.5 : 6.5; // css px
  const cellW = fontSize * 0.6;
  const cellH = fontSize * 1.0;
  const cols = Math.floor(width / cellW);
  const rows = Math.floor(height / cellH);
  // Cells are taller than wide, so sample rows with that aspect.
  const lum = sampleCells(img, cols, rows, (cols * cellW) / (rows * cellH));
  if (!lum) return false;

  const ctx = art.getContext('2d');
  if (!ctx) return false;
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.fillStyle = css('--bg', '#f4f4f1');
  ctx.fillRect(0, 0, width, height);
  ctx.fillStyle = css('--fg', '#141414');
  ctx.font = `500 ${fontSize}px "IBM Plex Mono", ui-monospace, monospace`;
  ctx.textBaseline = 'top';
  const offsetX = (width - cols * cellW) / 2;
  const offsetY = (height - rows * cellH) / 2;
  for (let y = 0; y < rows; y++) {
    let line = '';
    for (let x = 0; x < cols; x++) {
      const v = lum[y * cols + x];
      // Light areas (sky, background) stay paper, so the figure reads as a silhouette.
      if (v > 0.7) {
        line += ' ';
        continue;
      }
      line += RAMP[Math.min(RAMP.length - 1, Math.floor((v / 0.7) * (RAMP.length - 1)))];
    }
    ctx.fillText(line, offsetX, offsetY + y * cellH);
  }
  return true;
}

function paint(p: Portrait) {
  const ctx = p.canvas.getContext('2d');
  if (!ctx) return;
  const scale = p.canvas.width / p.img.clientWidth;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.drawImage(p.art, 0, 0);
  if (!p.pointer) return;
  const radius = Math.min(p.img.clientWidth, p.img.clientHeight) * 0.22;
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.save();
  ctx.beginPath();
  ctx.arc(p.pointer.x, p.pointer.y, radius, 0, Math.PI * 2);
  ctx.clip();
  // the photo, cropped the same way as object-fit: cover
  const { img } = p;
  const w = img.clientWidth;
  const h = img.clientHeight;
  const ratio = img.naturalWidth / img.naturalHeight;
  let sw = img.naturalWidth;
  let sh = img.naturalHeight;
  if (ratio > w / h) sw = sh * (w / h);
  else sh = sw / (w / h);
  ctx.drawImage(img, (img.naturalWidth - sw) / 2, (img.naturalHeight - sh) / 2, sw, sh, 0, 0, w, h);
  ctx.restore();
  ctx.beginPath();
  ctx.arc(p.pointer.x, p.pointer.y, radius, 0, Math.PI * 2);
  ctx.lineWidth = 1;
  ctx.strokeStyle = css('--fg', '#141414');
  ctx.stroke();
}

function portrait(figure: HTMLElement) {
  const img = figure.querySelector('img');
  if (!img) return;
  const canvas = document.createElement('canvas');
  canvas.setAttribute('aria-hidden', 'true');
  const p: Portrait = { figure, img, canvas, art: document.createElement('canvas'), pointer: null };

  const render = () => {
    if (drawArt(p)) {
      if (!canvas.isConnected) img.after(canvas);
      paint(p);
    }
  };
  const ready = () => document.fonts.ready.then(render);
  if (img.complete && img.naturalWidth) ready();
  else img.addEventListener('load', ready, { once: true });

  let frame = 0;
  const move = (event: PointerEvent) => {
    const box = canvas.getBoundingClientRect();
    p.pointer = { x: event.clientX - box.left, y: event.clientY - box.top };
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => paint(p));
  };
  canvas.addEventListener('pointermove', move);
  canvas.addEventListener('pointerdown', move);
  canvas.addEventListener('pointerleave', () => {
    p.pointer = null;
    paint(p);
  });

  let timer = 0;
  window.addEventListener('resize', () => {
    clearTimeout(timer);
    timer = window.setTimeout(render, 150);
  });
  new MutationObserver(render).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
}

/* ---------- the footer wordmark, in still dots ---------- */

function wordmark(canvas: HTMLCanvasElement) {
  const draw = () => {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width) return;
    const scale = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    const step = width < 600 ? 6 : 9;
    const cols = Math.ceil(width / step);
    const rows = Math.ceil(height / step);
    const off = document.createElement('canvas');
    off.width = cols;
    off.height = rows;
    const octx = off.getContext('2d', { willReadFrequently: true });
    const ctx = canvas.getContext('2d');
    if (!octx || !ctx) return;
    const word = (canvas.dataset.wordmark ?? 'SURYODAYA').toUpperCase();
    let size = rows;
    octx.font = `600 ${size}px "Inter Tight Variable", sans-serif`;
    const measured = octx.measureText(word).width;
    if (measured > cols) size *= cols / measured;
    octx.font = `600 ${size}px "Inter Tight Variable", sans-serif`;
    octx.textBaseline = 'middle';
    octx.fillText(word, 0, rows / 2 + 0.5);
    const data = octx.getImageData(0, 0, cols, rows).data;
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = css('--fg', '#141414');
    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < cols; x++) {
        const a = data[(y * cols + x) * 4 + 3] / 255;
        if (a < 0.25) continue;
        ctx.beginPath();
        ctx.arc(x * step + step / 2, y * step + step / 2, step * 0.42 * Math.min(1, a + 0.15), 0, Math.PI * 2);
        ctx.fill();
      }
    }
  };
  document.fonts.ready.then(draw);
  let timer = 0;
  window.addEventListener('resize', () => {
    clearTimeout(timer);
    timer = window.setTimeout(draw, 150);
  });
  new MutationObserver(draw).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
}

document.querySelectorAll<HTMLElement>('[data-ascii-portrait]').forEach(portrait);
document.querySelectorAll<HTMLCanvasElement>('canvas.dot-band').forEach(wordmark);

export {};
