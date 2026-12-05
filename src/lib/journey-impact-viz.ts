import type { JourneyImpact } from '../content/profile';

export type ImpactId = JourneyImpact['id'];

export const impactVizMeta: Record<
  ImpactId,
  { chartName: string; unit: string; secondaryUnit?: string }
> = {
  devanagari: { chartName: 'Devanagari tokenizer', unit: 'speakers' },
  'nepal-hospitals': { chartName: 'Danta Med', unit: 'doctors', secondaryUnit: 'hospitals' },
  'nepal-fintech': { chartName: 'Parichaya AI', unit: 'payment providers' },
  'nepal-disaster': { chartName: 'Ancoda Atlas (Bhotekoshi)', unit: 'people reached' },
  vista: { chartName: 'VISTA benchmark', unit: 'recorded sessions' },
};

const LOG_MIN = Math.log10(2);
const LOG_MAX = Math.log10(600_000_000);

export function logNorm(scale: number): number {
  const log = Math.log10(Math.max(scale, 2));
  return (log - LOG_MIN) / (LOG_MAX - LOG_MIN);
}

/** Proportional symbol radius (area ∝ value → r ∝ sqrt norm). */
export function bubbleRadius(scale: number, rMin: number, rMax: number): number {
  const t = Math.sqrt(logNorm(scale));
  return rMin + t * (rMax - rMin);
}

export function formatImpactValue(value: number): string {
  if (value >= 1_000_000) {
    const m = value / 1_000_000;
    return m >= 100 ? `${Math.round(m)}M` : `${m.toFixed(m >= 10 ? 0 : 1)}M`;
  }
  if (value >= 10_000) return `${Math.round(value / 1000)}k`;
  if (value >= 1000) return `${(value / 1000).toFixed(1).replace(/\.0$/, '')}k`;
  return String(value);
}

export interface ReachChartRow {
  id: ImpactId;
  name: string;
  unit: string;
  primary: number;
  primaryLabel: string;
  secondary?: number;
  secondaryLabel?: string;
  secondaryUnit?: string;
  barWidth: number;
  secondaryBarWidth?: number;
  href?: string;
}

export function reachChartRows(impacts: JourneyImpact[], barMaxWidth: number): ReachChartRow[] {
  return [...impacts]
    .sort((a, b) => b.impactScale - a.impactScale)
    .map((impact) => {
      const meta = impactVizMeta[impact.id];
      const primary = impact.impactScale;
      const secondary =
        impact.impactSites != null && impact.impactSites !== primary && meta.secondaryUnit
          ? impact.impactSites
          : undefined;
      return {
        id: impact.id,
        name: meta.chartName,
        unit: meta.unit,
        primary,
        primaryLabel: formatImpactValue(primary),
        secondary,
        secondaryLabel: secondary ? formatImpactValue(secondary) : undefined,
        secondaryUnit: meta.secondaryUnit,
        barWidth: logNorm(primary) * barMaxWidth,
        secondaryBarWidth: secondary ? logNorm(secondary) * barMaxWidth : undefined,
      };
    });
}

export const legendSamples = [
  { value: 2, label: '2' },
  { value: 17_000, label: '17k' },
  { value: 600_000_000, label: '600M' },
] as const;

export interface MapBubble {
  cx: number;
  cy: number;
  r: number;
  id: ImpactId;
}

export function mapBubble(impact: JourneyImpact, x: number, y: number, rMin: number, rMax: number): MapBubble {
  return {
    cx: x,
    cy: y,
    r: bubbleRadius(impact.impactScale, rMin, rMax),
    id: impact.id,
  };
}