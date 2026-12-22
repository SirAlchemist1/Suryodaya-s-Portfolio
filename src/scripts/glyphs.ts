/**
 * Glyphs: small terminal moments on every page, on top of the ASCII layer in ascii.ts.
 *
 * 1. Decode: the page title arrives as random characters that settle, left to right, into the words.
 * 2. Hover scramble: header, footer and "more" links shuffle their letters for a moment when pointed at.
 * 3. Counters: the home numbers roll through digits before they land.
 *
 * The real text is in the page from the start and is put back exactly when each effect ends, so
 * screen readers, search and copy-paste always get the words. Reduced motion turns all of it off.
 */

const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const GLYPHS = '<>-_/[]{}=+*^?#$%@~abcdefghknopqrstuvxyz0123456789';
const DIGITS = '0123456789';
const pick = (set: string) => set[Math.floor(Math.random() * set.length)];

/** Replace every letter that has not settled yet; spaces and punctuation keep their place. */
function frame(text: string, settled: number, set: string): string {
  let out = '';
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    out += i < settled || /\s/.test(ch) ? ch : pick(set);
  }
  return out;
}

/* 1. Decode the page title. Each character keeps the width of the letter it will become, so nothing reflows. */
function decode(h1: HTMLElement) {
  if (h1.dataset.decoded || h1.querySelector('img, svg, [lang="ne"]')) return;
  const html = h1.innerHTML;
  const text = h1.textContent ?? '';
  if (!text.trim() || text.length > 140) return;
  h1.dataset.decoded = '';
  h1.setAttribute('aria-label', text.trim());

  const cells: { span: HTMLSpanElement; ch: string }[] = [];
  const fragment = document.createDocumentFragment();
  for (const word of text.split(/(\s+)/)) {
    if (!word) continue;
    if (/^\s+$/.test(word)) {
      fragment.append(word);
      continue;
    }
    const wrap = document.createElement('span');
    wrap.className = 'glyph-word';
    wrap.setAttribute('aria-hidden', 'true');
    for (const ch of word) {
      const span = document.createElement('span');
      span.className = 'glyph-cell';
      span.textContent = ch;
      wrap.append(span);
      cells.push({ span, ch });
    }
    fragment.append(wrap);
  }
  h1.replaceChildren(fragment);
  // Lock each cell to its real letter's width before scrambling.
  for (const cell of cells) cell.span.style.width = `${cell.span.getBoundingClientRect().width}px`;

  const start = performance.now();
  const total = Math.min(1100, 380 + cells.length * 18);
  const tick = (now: number) => {
    const p = Math.min(1, (now - start) / total);
    const settled = Math.floor(p * p * cells.length * 1.02);
    cells.forEach((cell, i) => {
      if (i < settled) {
        cell.span.textContent = cell.ch;
        cell.span.classList.remove('is-noise');
      } else {
        cell.span.textContent = pick(GLYPHS);
        cell.span.classList.add('is-noise');
      }
    });
    if (p < 1) requestAnimationFrame(tick);
    else {
      h1.innerHTML = html;
      h1.removeAttribute('aria-label');
      h1.classList.add('is-decoded');
    }
  };
  requestAnimationFrame(tick);
}

/* 2. Hover scramble on small links. */
function scrambleOnHover(link: HTMLElement) {
  if (link.children.length > 0) return; // only plain-text links
  const text = link.textContent ?? '';
  if (!text.trim()) return;
  let running = false;
  link.addEventListener('pointerenter', () => {
    if (running) return;
    running = true;
    link.style.minWidth = `${link.getBoundingClientRect().width}px`;
    const start = performance.now();
    const step = (now: number) => {
      const p = Math.min(1, (now - start) / 320);
      link.textContent = frame(text, Math.floor(p * text.length), GLYPHS.toLowerCase());
      if (p < 1) requestAnimationFrame(step);
      else {
        link.textContent = text;
        link.style.minWidth = '';
        running = false;
      }
    };
    requestAnimationFrame(step);
  });
}

/* 3. Home counters: roll the digits once, the first time they come into view. */
function rollNumbers() {
  const values = [...document.querySelectorAll<HTMLElement>('[data-roll]')];
  if (values.length === 0) return;
  const seen = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        const el = entry.target as HTMLElement;
        seen.unobserve(el);
        const text = el.textContent ?? '';
        el.style.minWidth = `${el.getBoundingClientRect().width}px`;
        const start = performance.now();
        const step = (now: number) => {
          const p = Math.min(1, (now - start) / 900);
          let settled = Math.floor(p * text.length);
          if (p >= 1) settled = text.length;
          let out = '';
          for (let i = 0; i < text.length; i += 1) out += i < settled || !/\d/.test(text[i]) ? text[i] : pick(DIGITS);
          el.textContent = out;
          if (p < 1) requestAnimationFrame(step);
          else el.style.minWidth = '';
        };
        requestAnimationFrame(step);
      }
    },
    { threshold: 0.6 },
  );
  values.forEach((el) => seen.observe(el));
}

if (!reduce) {
  const title = document.querySelector<HTMLElement>('main h1');
  // Measure letters in the real font, not the fallback.
  if (title) document.fonts.ready.then(() => decode(title));
  document
    .querySelectorAll<HTMLElement>('.head-nav a, .site-foot a, .more a, .crumb a')
    .forEach(scrambleOnHover);
  rollNumbers();
}
