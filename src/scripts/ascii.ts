/**
 * The ASCII layer. Pictures on the site are redrawn on a canvas laid over them:
 *
 *   glyph  the middle of the picture becomes characters spelling the work's own words
 *   dots   a cobalt halftone
 *   pixel  the picture in four tones of square blocks
 *   erode  the photo stays, and paper squares eat into its top and bottom edges
 *
 * Hover or focus shows the real photo. The real <img> stays in the page for
 * screen readers, no-JS and print. Reduced motion keeps every frame still.
 */

type Mode = 'glyph' | 'dots' | 'pixel' | 'erode';

const MODES: Mode[] = ['glyph', 'dots', 'erode', 'pixel'];
const TARGETS = ['.wall img:not(.tile-still)', '.art-grid img', '.media-box img', '[data-ascii] img', 'img[data-ascii]'];
const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
let paused = false;
try {
  paused = localStorage.getItem('motion') === 'paused';
} catch {
  /* storage blocked */
}
const moving = () => !still && !paused;

const css = (name: string, fallback: string) =>
  getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
let palette = { ink: '#141414', paper: '#f4f4f1', cobalt: '#2f3fd8' };
const readPalette = () => {
  palette = { ink: css('--fg', '#141414'), paper: css('--bg', '#f4f4f1'), cobalt: css('--cobalt', '#2f3fd8') };
};

/** A stable pseudo-random number for a cell, so frames don't shimmer on redraw. */
const hash = (x: number, y: number, seed = 0) => {
  const n = Math.sin(x * 127.1 + y * 311.7 + seed * 74.7) * 43758.5453;
  return n - Math.floor(n);
};

const withAlpha = (hex: string, alpha: number) => {
  const h = hex.replace('#', '');
  const full = h.length === 3 ? [...h].map((c) => c + c).join('') : h.slice(0, 6);
  const [r, g, b] = [0, 2, 4].map((i) => parseInt(full.slice(i, i + 2), 16));
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
};

interface Piece {
  img: HTMLImageElement;
  canvas: HTMLCanvasElement;
  mode: Mode;
  glyphs: string;
  lum: Float32Array;
  cols: number;
  rows: number;
  cell: number;
  offset: number;
  visible: boolean;
}

const pieces: Piece[] = [];

function glyphsFor(img: HTMLImageElement): string {
  const own = img.closest<HTMLElement>('[data-glyphs]')?.dataset.glyphs;
  const words = own || img.alt || 'SURYODAYA';
  const clean = words.toUpperCase().replace(/[^\p{L}\p{N}]+/gu, ' ').trim();
  return clean.length > 2 ? `${clean} ` : 'ASCII ';
}

/** Brightness of each cell, sampled the way object-fit: cover crops the picture. */
function sample(img: HTMLImageElement, cols: number, rows: number): Float32Array | null {
  const off = document.createElement('canvas');
  off.width = cols;
  off.height = rows;
  const ctx = off.getContext('2d', { willReadFrequently: true });
  const out = new Float32Array(cols * rows).fill(1);
  if (!ctx) return null;
  const boxRatio = cols / rows;
  const imgRatio = img.naturalWidth / img.naturalHeight;
  let sw = img.naturalWidth;
  let sh = img.naturalHeight;
  if (imgRatio > boxRatio) sw = sh * boxRatio;
  else sh = sw / boxRatio;
  const sx = (img.naturalWidth - sw) / 2;
  const sy = (img.naturalHeight - sh) / 2;
  try {
    ctx.drawImage(img, sx, sy, sw, sh, 0, 0, cols, rows);
    const data = ctx.getImageData(0, 0, cols, rows).data;
    for (let i = 0; i < cols * rows; i++) {
      const a = data[i * 4 + 3] / 255;
      const l = (0.2126 * data[i * 4] + 0.7152 * data[i * 4 + 1] + 0.0722 * data[i * 4 + 2]) / 255;
      out[i] = l * a + (1 - a);
    }
  } catch {
    return null; // a picture from another origin can't be read: leave it as a photo
  }
  return out;
}

function draw(piece: Piece) {
  const { canvas, mode, cols, rows, cell, lum, glyphs, offset } = piece;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;
  const cw = w / cols;
  const ch = h / rows;
  ctx.clearRect(0, 0, w, h);

  if (mode === 'dots' || mode === 'pixel') {
    ctx.fillStyle = palette.paper;
    ctx.fillRect(0, 0, w, h);
  }
  if (mode === 'glyph') {
    ctx.font = `500 ${Math.round(ch * 0.92)}px "IBM Plex Mono", ui-monospace, monospace`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
  }

  for (let y = 0; y < rows; y++) {
    for (let x = 0; x < cols; x++) {
      const l = lum[y * cols + x];
      const dark = 1 - l;
      const px = x * cw;
      const py = y * ch;

      if (mode === 'dots') {
        const r = Math.max(0, dark * cw * 0.58);
        if (r < 0.4) continue;
        ctx.fillStyle = palette.cobalt;
        ctx.beginPath();
        ctx.arc(px + cw / 2, py + ch / 2, r, 0, Math.PI * 2);
        ctx.fill();
      } else if (mode === 'pixel') {
        const level = Math.min(3, Math.floor(dark * 4.2));
        if (level === 0) continue;
        ctx.fillStyle = withAlpha(palette.cobalt, [0, 0.28, 0.62, 1][level]);
        ctx.fillRect(px + 0.5, py + 0.5, cw - 1, ch - 1);
      } else if (mode === 'erode') {
        const fromEdge = Math.min(y, rows - 1 - y) / rows;
        const chance = 1 - fromEdge / 0.2;
        if (hash(x, y, 3) < chance * 0.85) {
          ctx.fillStyle = palette.paper;
          ctx.fillRect(px, py, cw + 0.5, ch + 0.5);
        }
      } else {
        // glyph: a ragged oval in the middle turns to characters; the edges stay photo.
        const dx = (x + 0.5) / cols - 0.5;
        const dy = (y + 0.5) / rows - 0.52;
        const edge = 0.36 + hash(x, y, 7) * 0.07;
        if (dx * dx * 1.1 + dy * dy > edge * edge) continue;
        ctx.fillStyle = palette.paper;
        ctx.fillRect(px, py, cw + 0.5, ch + 0.5);
        if (dark < 0.12) continue;
        const index = (y * cols + x + offset) % glyphs.length;
        const char = glyphs[index] === ' ' ? '·' : glyphs[index];
        ctx.fillStyle = dark > 0.55 ? palette.ink : withAlpha(palette.cobalt, 0.35 + dark);
        ctx.fillText(char, px + cw / 2, py + ch / 2 + 0.5);
      }
    }
  }
  void cell;
}

function layout(piece: Piece) {
  const { img, canvas } = piece;
  const width = img.clientWidth;
  const height = img.clientHeight;
  if (width < 60 || height < 60) {
    canvas.hidden = true;
    return;
  }
  canvas.hidden = false;
  canvas.style.left = `${img.offsetLeft}px`;
  canvas.style.top = `${img.offsetTop}px`;
  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  piece.cell = piece.mode === 'pixel' || piece.mode === 'erode' ? 12 : piece.mode === 'dots' ? 8 : 9;
  piece.cols = Math.max(8, Math.round(width / piece.cell));
  piece.rows = Math.max(8, Math.round(height / (piece.mode === 'glyph' ? piece.cell * 1.25 : piece.cell)));
  const lum = sample(img, piece.cols, piece.rows);
  if (!lum) {
    canvas.hidden = true;
    return;
  }
  // Figures on white would lose their labels as glyphs, dots or blocks: only their edges erode.
  const mean = lum.reduce((sum, v) => sum + v, 0) / lum.length;
  if (mean > 0.82) piece.mode = 'erode';
  piece.lum = lum;
  draw(piece);
}

function attach(img: HTMLImageElement, index: number) {
  if (img.dataset.asciiDone || img.closest('[data-no-ascii]') || /\.svg($|\?)/.test(img.currentSrc || img.src)) return;
  img.dataset.asciiDone = '1';
  const host = img.parentElement;
  if (!host) return;
  host.classList.add('ascii-host');
  const canvas = document.createElement('canvas');
  canvas.className = 'ascii-canvas';
  canvas.setAttribute('aria-hidden', 'true');
  host.appendChild(canvas);
  const asked = (img.dataset.ascii || img.closest<HTMLElement>('[data-ascii]')?.dataset.ascii) as Mode | undefined;
  const piece: Piece = {
    img,
    canvas,
    mode: asked && MODES.includes(asked) ? asked : MODES[index % MODES.length],
    glyphs: glyphsFor(img),
    lum: new Float32Array(0),
    cols: 0,
    rows: 0,
    cell: 9,
    offset: 0,
    visible: false,
  };
  pieces.push(piece);
  const go = () => {
    layout(piece);
    seen.observe(img);
  };
  if (img.complete && img.naturalWidth) go();
  else img.addEventListener('load', go, { once: true });
}

const seen = new IntersectionObserver((entries) => {
  for (const entry of entries) {
    const piece = pieces.find((p) => p.img === entry.target);
    if (piece) piece.visible = entry.isIntersecting;
  }
});

function scan() {
  document.querySelectorAll<HTMLImageElement>(TARGETS.join(',')).forEach((img, index) => attach(img, index));
}

/* ---- the halftone band above the footer: the name, set in dots ---- */
let wordCache = { key: '', mask: new Uint8Array(0) };
function wordmark(w: number, h: number, step: number): Uint8Array {
  const key = `${w}x${h}x${step}`;
  if (wordCache.key === key) return wordCache.mask;
  const cols = Math.ceil(w / step);
  const rows = Math.ceil(h / step);
  const off = document.createElement('canvas');
  off.width = cols;
  off.height = rows;
  const ctx = off.getContext('2d', { willReadFrequently: true });
  const mask = new Uint8Array(cols * rows);
  if (ctx) {
    const word = (document.querySelector<HTMLElement>('[data-wordmark]')?.dataset.wordmark ?? 'SURYODAYA').toUpperCase();
    let size = rows * 0.9;
    ctx.font = `600 ${size}px "Inter Tight Variable", sans-serif`;
    const fit = ctx.measureText(word).width;
    if (fit > cols * 0.96) size *= (cols * 0.96) / fit;
    ctx.font = `600 ${size}px "Inter Tight Variable", sans-serif`;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'center';
    ctx.fillText(word, cols / 2, rows / 2 + 0.5);
    const data = ctx.getImageData(0, 0, cols, rows).data;
    for (let i = 0; i < mask.length; i++) mask[i] = data[i * 4 + 3] > 110 ? 1 : 0;
  }
  wordCache = { key, mask };
  return mask;
}

function dotBand(canvas: HTMLCanvasElement) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  let visible = true;
  new IntersectionObserver(([entry]) => (visible = entry.isIntersecting)).observe(canvas);
  const frame = (t: number) => {
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * ratio)) {
      canvas.width = Math.round(w * ratio);
      canvas.height = Math.round(h * ratio);
    }
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = palette.cobalt;
    const step = w < 600 ? 7 : 11;
    const mask = wordmark(w, h, step);
    const time = t / 2600;
    for (let y = step / 2; y < h; y += step) {
      for (let x = step / 2; x < w; x += step) {
        const wave = Math.sin(x / 90 + time) * Math.cos(y / 40 - time * 0.7) + Math.sin((x + y) / 140 - time * 0.5);
        const fade = Math.sin((y / h) * Math.PI);
        const inWord = mask[Math.floor(y / step) * Math.ceil(w / step) + Math.floor(x / step)] === 1;
        const r = inWord ? step * 0.42 + wave * 0.6 : Math.max(0, (wave * 0.5 + 0.55) * fade * 1.6);
        if (r < 0.35) continue;
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  };
  frame(0);
  document.fonts?.ready.then(() => {
    wordCache.key = '';
    frame(0);
  });
  if (still) return;
  let last = 0;
  const loop = (t: number) => {
    if (moving() && visible && t - last > 50) {
      frame(t);
      last = t;
    }
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}

/* ---- columns of characters falling behind the home page's opening ---- */
function glyphRain(canvas: HTMLCanvasElement) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const text = (canvas.dataset.glyphs || 'SURYODAYA ').toUpperCase();
  const size = 13;
  let drops: number[] = [];
  const resize = () => {
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(canvas.clientWidth * ratio);
    canvas.height = Math.round(canvas.clientHeight * ratio);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    const cols = Math.floor(canvas.clientWidth / (size * 1.6));
    drops = Array.from({ length: cols }, (_, i) => -hash(i, 1) * 40);
  };
  resize();
  window.addEventListener('resize', resize);
  const paint = (advance: boolean) => {
    ctx.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);
    ctx.font = `400 ${size}px "IBM Plex Mono", monospace`;
    drops.forEach((head, i) => {
      if (hash(i, 9) < 0.7) return; // sparse columns, so the name stays clean
      const x = i * size * 1.6;
      const length = 6 + Math.floor(hash(i, 4) * 18);
      for (let k = 0; k < length; k++) {
        const row = Math.floor(head) - k;
        if (row < 0) continue;
        ctx.fillStyle = withAlpha(palette.cobalt, k === 0 ? 0.32 : 0.16 * (1 - k / length));
        ctx.fillText(text[(row + i * 7) % text.length], x, row * size);
      }
      if (advance) drops[i] = head > canvas.clientHeight / size + length ? 0 : head + 0.35 + hash(i, 2) * 0.4;
    });
  };
  if (still) {
    drops = drops.map((_, i) => 8 + hash(i, 5) * 22);
    paint(false);
    return;
  }
  let last = 0;
  const loop = (t: number) => {
    if (moving() && t - last > 33) {
      paint(true);
      last = t;
    }
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}

/* ---- start ---- */
document.querySelectorAll<HTMLButtonElement>('[data-motion-toggle]').forEach((button) => {
  const show = () => {
    button.setAttribute('aria-pressed', String(paused));
    button.textContent = paused ? 'Play motion' : 'Pause motion';
  };
  show();
  if (still) button.hidden = true;
  button.addEventListener('click', () => {
    paused = !paused;
    try {
      localStorage.setItem('motion', paused ? 'paused' : 'playing');
    } catch {
      /* storage blocked: the choice lasts for this page */
    }
    show();
  });
});
readPalette();
scan();
document.querySelectorAll<HTMLCanvasElement>('canvas.dot-band').forEach(dotBand);
document.querySelectorAll<HTMLCanvasElement>('canvas.glyph-rain').forEach(glyphRain);

let resizeTimer = 0;
window.addEventListener('resize', () => {
  clearTimeout(resizeTimer);
  resizeTimer = window.setTimeout(() => pieces.forEach(layout), 180);
});

new MutationObserver(() => {
  readPalette();
  pieces.forEach(draw);
}).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

// Glyph pictures flicker: a few characters change every couple of seconds.
if (!still) {
  window.setInterval(() => {
    if (!moving()) return;
    for (const piece of pieces) {
      if (piece.visible && piece.mode === 'glyph') {
        piece.offset += 1 + Math.floor(Math.random() * 3);
        draw(piece);
      }
    }
  }, 2200);
}

// Images that arrive later (lightboxes, filters) are picked up too.
new MutationObserver(() => scan()).observe(document.body, { childList: true, subtree: true });
export {};
