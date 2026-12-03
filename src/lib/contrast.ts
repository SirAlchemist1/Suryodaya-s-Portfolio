// WCAG 2.x contrast helpers shared by scripts/contrast.ts and /styleguide.
// Kept dependency-free so Node can run it directly with type stripping.

export type Theme = 'dark' | 'light';

export interface Pair {
  fg: string;
  bg: string;
  min: number;
  use: string;
}

export interface PairResult extends Pair {
  theme: Theme;
  fgHex: string;
  bgHex: string;
  ratio: number;
  pass: boolean;
}

export const pairs: Pair[] = [
  { fg: 'fg', bg: 'bg', min: 4.5, use: 'body text' },
  { fg: 'fg', bg: 'bg-2', min: 4.5, use: 'body text on panel' },
  { fg: 'fg-muted', bg: 'bg', min: 4.5, use: 'muted text / meta' },
  { fg: 'fg-muted', bg: 'bg-2', min: 4.5, use: 'muted text on panel' },
  { fg: 'link', bg: 'bg', min: 4.5, use: 'links' },
  { fg: 'link', bg: 'bg-2', min: 4.5, use: 'links on panel' },
  { fg: 'accent', bg: 'bg', min: 3, use: 'accent UI / large text' },
  { fg: 'focus', bg: 'bg', min: 3, use: 'focus ring' },
  { fg: 'focus', bg: 'bg-2', min: 3, use: 'focus ring on panel' },
  { fg: 'chip-ink', bg: 'status-deployed', min: 4.5, use: 'chip: deployed / in use' },
  { fg: 'chip-ink', bg: 'status-under-review', min: 4.5, use: 'chip: under review' },
  { fg: 'chip-ink', bg: 'status-in-progress', min: 4.5, use: 'chip: in progress' },
  { fg: 'chip-ink', bg: 'status-coming-soon', min: 4.5, use: 'chip: coming soon' },
];

function block(css: string, selector: string): Record<string, string> {
  const start = css.indexOf(`${selector} {`);
  if (start === -1) return {};
  const body = css.slice(css.indexOf('{', start) + 1, css.indexOf('}', start));
  const vars: Record<string, string> = {};
  for (const m of body.matchAll(/--([\w-]+):\s*([^;]+);/g)) vars[m[1]] = m[2].trim();
  return vars;
}

export function parseTokens(css: string): Record<Theme, Record<string, string>> {
  const base = block(css, ':root');
  const light = { ...base, ...block(css, ":root[data-theme='light']") };
  const resolve = (vars: Record<string, string>) => {
    const out: Record<string, string> = {};
    for (const key of Object.keys(vars)) {
      let v = vars[key];
      for (let i = 0; i < 5 && v.startsWith('var('); i++) v = vars[v.slice(6, -1)] ?? v;
      out[key] = v;
    }
    return out;
  };
  return { dark: resolve(base), light: resolve(light) };
}

function luminance(hex: string): number {
  const h = hex.replace('#', '');
  const full = h.length === 3 ? [...h].map((c) => c + c).join('') : h;
  const [r, g, b] = [0, 2, 4].map((i) => {
    const c = parseInt(full.slice(i, i + 2), 16) / 255;
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

export function ratio(a: string, b: string): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}

export function checkAll(css: string): PairResult[] {
  const themes = parseTokens(css);
  return (['dark', 'light'] as const).flatMap((theme) =>
    pairs.map((p) => {
      const fgHex = themes[theme][p.fg];
      const bgHex = themes[theme][p.bg];
      const r = ratio(fgHex, bgHex);
      return { ...p, theme, fgHex, bgHex, ratio: Math.round(r * 100) / 100, pass: r >= p.min };
    }),
  );
}
