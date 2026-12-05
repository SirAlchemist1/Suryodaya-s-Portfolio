import type { JourneyImpact } from '../content/profile';

/** Deterministic 0–1 from index (stable dot layouts at build time). */
function unit(i: number, salt: number) {
  const v = Math.sin(i * 12.9898 + salt * 78.233) * 43758.5453;
  return v - Math.floor(v);
}

export function logDotCount(scale: number, max = 44): number {
  const log = Math.log10(Math.max(scale, 2));
  return Math.min(max, Math.max(3, Math.round(log * 5.2)));
}

export function reachRingRadius(scale: number): number {
  const log = Math.log10(Math.max(scale, 2));
  return 1.8 + (log / 8.85) * 8.2;
}

export function dotsInEllipse(cx: number, cy: number, rx: number, ry: number, count: number, salt: number) {
  const out: { x: number; y: number }[] = [];
  for (let i = 0; i < count; i++) {
    const angle = unit(i, salt) * Math.PI * 2;
    const r = Math.sqrt(unit(i, salt + 1));
    out.push({ x: cx + rx * r * Math.cos(angle), y: cy + ry * r * Math.sin(angle) });
  }
  return out;
}

export function dotsAlongRiver(cx: number, cy: number, count: number, salt: number) {
  const out: { x: number; y: number }[] = [];
  for (let i = 0; i < count; i++) {
    const t = unit(i, salt);
    const spread = (unit(i, salt + 2) - 0.5) * 2.2;
    out.push({
      x: cx - 2.5 + t * 5.5 + spread * 0.35,
      y: cy - 1.2 + t * 2.4 + spread,
    });
  }
  return out;
}

export function vistaTicks(cx: number, cy: number, radius: number, count: number) {
  const out: { x1: number; y1: number; x2: number; y2: number }[] = [];
  for (let i = 0; i < count; i++) {
    const angle = (i / count) * Math.PI * 2 - Math.PI / 2;
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    out.push({
      x1: cx + radius * c,
      y1: cy + radius * 0.62 * s,
      x2: cx + (radius + 0.55) * c,
      y2: cy + (radius + 0.55) * 0.62 * s,
    });
  }
  return out;
}

export type ImpactGlyph =
  | { kind: 'language'; cx: number; cy: number; rx: number; ry: number; dots: { x: number; y: number }[] }
  | {
      kind: 'clinical';
      cx: number;
      cy: number;
      sites: { x: number; y: number }[];
      dots: { x: number; y: number }[];
    }
  | { kind: 'identity'; cx: number; cy: number; nodes: { x: number; y: number }[] }
  | { kind: 'flood'; cx: number; cy: number; dots: { x: number; y: number }[] }
  | {
      kind: 'assistive';
      cx: number;
      cy: number;
      rx: number;
      ry: number;
      ticks: { x1: number; y1: number; x2: number; y2: number }[];
    };

export function impactGlyph(impact: JourneyImpact, x: number, y: number, preview = false): ImpactGlyph {
  const maxDots = preview ? 14 : undefined;
  const scale = impact.impactScale;
  const salt = impact.id.length * 3.17;

  switch (impact.id) {
    case 'devanagari': {
      const rx = reachRingRadius(scale);
      const ry = rx * 0.62;
      const n = logDotCount(scale, maxDots ?? 48);
      return { kind: 'language', cx: x, cy: y, rx, ry, dots: dotsInEllipse(x, y, rx * 0.92, ry * 0.92, n, salt) };
    }
    case 'nepal-hospitals': {
      const sites = impact.impactSites ?? 2;
      const sitePos = Array.from({ length: sites }, (_, i) => ({
        x: x + (i - (sites - 1) / 2) * 1.6,
        y: y + (i % 2 === 0 ? -0.7 : 0.6),
      }));
      const n = Math.min(maxDots ?? scale, scale);
      return {
        kind: 'clinical',
        cx: x,
        cy: y,
        sites: sitePos,
        dots: dotsInEllipse(x, y, 2.1, 1.5, n, salt + 1),
      };
    }
    case 'nepal-fintech': {
      const n = impact.impactSites ?? scale;
      return {
        kind: 'identity',
        cx: x,
        cy: y,
        nodes: Array.from({ length: n }, (_, i) => ({
          x: x + (i - (n - 1) / 2) * 2.2,
          y: y + (i === 0 ? -0.5 : 0.55),
        })),
      };
    }
    case 'nepal-disaster': {
      const n = logDotCount(scale, maxDots ?? 38);
      return { kind: 'flood', cx: x, cy: y, dots: dotsAlongRiver(x, y, n, salt) };
    }
    case 'vista': {
      const rx = reachRingRadius(scale);
      const ry = rx * 0.62;
      const tickN = Math.min(maxDots ?? 36, Math.max(12, Math.round(scale / 40)));
      return { kind: 'assistive', cx: x, cy: y, rx, ry, ticks: vistaTicks(x, y, rx, tickN) };
    }
    default:
      return { kind: 'flood', cx: x, cy: y, dots: [{ x, y }] };
  }
}