export type Theme = 'light' | 'dark';

export interface Pair {
  fg: string;
  bg: string;
  min: number;
  use: string;
}

const pairs: Pair[] = [
  { fg: 'fg', bg: 'bg', min: 4.5, use: 'body text' },
  { fg: 'fg-muted', bg: 'bg', min: 4.5, use: 'muted text' },
  { fg: 'link', bg: 'bg', min: 4.5, use: 'links' },
  { fg: 'fg-muted', bg: 'bg-2', min: 4.5, use: 'muted text on panels' },
  // Status labels are small italic text in the status colour, on paper.
  { fg: 'status-deployed', bg: 'bg', min: 4.5, use: 'status: deployed' },
  { fg: 'status-under-review', bg: 'bg', min: 4.5, use: 'status: under review' },
  { fg: 'status-in-progress', bg: 'bg', min: 4.5, use: 'status: in progress' },
  { fg: 'status-coming-soon', bg: 'bg', min: 4.5, use: 'status: coming soon' },
];

function block(css: string, selector: string): Record<string, string> {
  const start = css.indexOf(`${selector} {`);
  if (start === -1) return {};
  const body = css.slice(css.indexOf('{', start) + 1, css.indexOf('}', start));
  const vars: Record<string, string> = {};
  for (const match of body.matchAll(/--([\w-]+):\s*([^;]+);/g)) vars[match[1]] = match[2].trim();
  return vars;
}

function resolve(vars: Record<string, string>): Record<string, string> {
  const out: Record<string, string> = {};
  for (const key of Object.keys(vars)) {
    let value = vars[key];
    for (let i = 0; i < 5 && value.startsWith('var('); i++) value = vars[value.slice(6, -1)] ?? value;
    out[key] = value;
  }
  return out;
}

function luminance(hex: string): number {
  const full = hex.replace('#', '');
  const [r, g, b] = [0, 2, 4].map((index) => {
    const channel = parseInt(full.slice(index, index + 2), 16) / 255;
    return channel <= 0.03928 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function ratio(a: string, b: string): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}

export function checkTokens(css: string): { theme: Theme; use: string; ratio: number; pass: boolean }[] {
  const light = resolve(block(css, ':root'));
  const dark = resolve({ ...block(css, ':root'), ...block(css, ":root[data-theme='dark']") });
  return (['light', 'dark'] as const).flatMap((theme) => {
    const colors = theme === 'light' ? light : dark;
    return pairs.map((pair) => {
      const value = ratio(colors[pair.fg], colors[pair.bg]);
      return { theme, use: pair.use, ratio: Math.round(value * 100) / 100, pass: value >= pair.min };
    });
  });
}
