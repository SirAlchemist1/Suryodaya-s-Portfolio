/**
 * Motion, after wellmade's landing-pages snippets. Each kind is used once, on purpose:
 *
 * 1. Reveal: list items fade and rise 12px as they enter, staggered, once. Never the hero.
 * 2. Video loops play only while on screen.
 * 3. Pause motion (WCAG 2.2.2): one footer button stops every loop and GIF on the page.
 * 4. Word fill: the [data-say] sentence goes from pale to ink. On a wide screen the home
 *    "Next" sentence is pinned, so the page holds until the sentence is full.
 * 5. Wordmark rise: the dotted name in the footer rises into place.
 * 6. The dock hides on the way down, returns on the way up, and keeps a hairline of progress.
 *
 * Hidden states exist only once this script runs (the `js` class on <html> comes from an
 * inline head script), so visitors without JavaScript see everything. Reduced motion shows
 * every final state at once, and nothing is pinned.
 */

const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const wide = window.matchMedia('(min-width: 1024px)');
const root = document.documentElement;
const clamp = (v: number) => Math.min(1, Math.max(0, v));

/* Pins only on a wide screen, and never when motion is reduced. */
let pinned = false;
const setPin = () => {
  pinned = !reduce && wide.matches && Boolean(document.querySelector('[data-statement]'));
  root.classList.toggle('pin', pinned);
};

/* 1. Reveal. Running prose (the home "Before" column, the about page) stays put. */
const REVEAL_GROUPS = ['.work', '.papers', '.try', '.art-grid', '.research-list', 'main ol:has(> li.work-row)'];
for (const selector of REVEAL_GROUPS) {
  document.querySelectorAll<HTMLElement>(selector).forEach((group) => {
    [...group.children].forEach((child, i) => {
      if (!(child instanceof HTMLElement)) return;
      child.dataset.reveal = '';
      child.style.setProperty('--i', String(Math.min(i, 8)));
    });
  });
}
const revealed = new IntersectionObserver(
  (entries) => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      entry.target.classList.add('is-in');
      revealed.unobserve(entry.target);
    }
  },
  { rootMargin: '0px 0px -8% 0px' },
);
document.querySelectorAll('[data-reveal]').forEach((el) => (reduce ? el.classList.add('is-in') : revealed.observe(el)));

/* 2 and 3. Loops on screen, and one switch to pause them all */
let paused = reduce;
try {
  if (localStorage.getItem('motion') === 'paused') paused = true;
} catch {
  /* storage blocked */
}
const videos = [...document.querySelectorAll<HTMLVideoElement>('video[loop]')];
const onScreen = new Set<HTMLVideoElement>();
const watch = new IntersectionObserver(
  (entries) => {
    for (const { target, isIntersecting } of entries) {
      const video = target as HTMLVideoElement;
      if (isIntersecting) {
        onScreen.add(video);
        if (!paused) video.play().catch(() => {});
      } else {
        onScreen.delete(video);
        video.pause();
      }
    }
  },
  { threshold: 0.25 },
);
videos.forEach((video) => {
  video.autoplay = false;
  video.pause();
  watch.observe(video);
});

const applyMotion = () => {
  root.classList.toggle('motion-paused', paused);
  videos.forEach((video) => (paused || !onScreen.has(video) ? video.pause() : video.play().catch(() => {})));
  document.querySelectorAll<HTMLButtonElement>('[data-motion-toggle]').forEach((button) => {
    button.setAttribute('aria-pressed', String(paused));
    button.textContent = paused ? 'Play motion' : 'Pause motion';
  });
};
document.querySelectorAll<HTMLButtonElement>('[data-motion-toggle]').forEach((button) => {
  button.hidden = videos.length === 0 && !document.querySelector('.thumb-motion, .tile-motion');
  button.addEventListener('click', () => {
    paused = !paused;
    try {
      localStorage.setItem('motion', paused ? 'paused' : 'playing');
    } catch {
      /* storage blocked: the choice lasts for this page */
    }
    applyMotion();
  });
});
applyMotion();

/* 4. Word fill, 5. wordmark rise, 6. dock: one scroll loop */
const dock = document.querySelector<HTMLElement>('[data-dock-bar]');
let lastY = window.scrollY;
if (dock) dock.addEventListener('focusin', () => dock.classList.remove('is-hidden'));

const statements = [...document.querySelectorAll<HTMLElement>('[data-say]')].map((para) => {
  const words: HTMLElement[] = [];
  const walker = document.createTreeWalker(para, NodeFilter.SHOW_TEXT);
  const texts: Text[] = [];
  while (walker.nextNode()) texts.push(walker.currentNode as Text);
  for (const text of texts) {
    const parts = (text.textContent ?? '').split(/(\s+)/);
    const fragment = document.createDocumentFragment();
    for (const part of parts) {
      if (!part) continue;
      if (/^\s+$/.test(part)) {
        fragment.append(part);
        continue;
      }
      const span = document.createElement('span');
      span.className = 'w';
      span.textContent = part;
      words.push(span);
      fragment.append(span);
    }
    text.replaceWith(fragment);
  }
  para.classList.add('say');
  return { para, words, pinRoot: para.closest<HTMLElement>('[data-statement]') };
});
const wordmark = document.querySelector<HTMLElement>('.dot-band');

const readingHeld = () => {
  const palette = document.querySelector<HTMLDialogElement>('[data-palette]');
  const passport = document.querySelector('#passport');
  return Boolean(palette?.open || passport?.matches(':popover-open') || dock?.matches(':focus-within'));
};

let ticking = false;
const frame = () => {
  ticking = false;
  const vh = window.innerHeight;
  const y = window.scrollY;

  if (dock) {
    const max = root.scrollHeight - vh;
    dock.style.setProperty('--sp', max > 0 ? (y / max).toFixed(4) : '0');
    dock.classList.toggle('is-scrolled', y > 8);
    if (!reduce) {
      if (readingHeld() || y < lastY - 6 || y < 120) dock.classList.remove('is-hidden');
      else if (y > lastY + 6 && y > 120) dock.classList.add('is-hidden');
    }
    lastY = y;
  }

  for (const { para, words, pinRoot } of statements) {
    let p = 1;
    if (!reduce) {
      if (pinned && pinRoot) {
        const r = pinRoot.getBoundingClientRect();
        const travel = r.height - vh;
        /* The last 15% of the pin holds the finished sentence. */
        p = travel > 1 ? clamp(-r.top / travel / 0.85) : 1;
      } else {
        const r = para.getBoundingClientRect();
        p = clamp((vh * 0.85 - r.top) / (vh * 0.85 - vh * 0.5 + r.height));
      }
    }
    const lit = Math.round(p * words.length);
    words.forEach((w, i) => w.classList.toggle('is-lit', i < lit));
  }
  if (wordmark && !reduce) {
    const r = wordmark.getBoundingClientRect();
    wordmark.style.setProperty('--fp', String(clamp((vh - r.top) / Math.min(r.height * 2.2, vh * 0.9))));
  }
};
const request = () => {
  if (!ticking) {
    ticking = true;
    requestAnimationFrame(frame);
  }
};
window.addEventListener('scroll', request, { passive: true });
window.addEventListener('resize', request);
wide.addEventListener('change', () => {
  setPin();
  request();
});
setPin();
frame();

export {};
