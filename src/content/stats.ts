/**
 * By the numbers. Every figure here must already appear in profile.ts: each stat
 * names the exact text (`evidence`) that backs it, and the build fails if that text
 * is missing from profile.ts. Add a stat by adding its fact to profile.ts first.
 */
import profileSource from './profile.ts?raw';

export interface Stat {
  value: string;
  label: string;
  /** Exact text in profile.ts that states this number. */
  evidence: string;
  href?: string;
}

export const statGroups: { title: string; stats: Stat[] }[] = [
  {
    title: 'The research',
    stats: [
      { value: '1,000+', label: 'sessions I recorded with smart glasses for VISTA', evidence: 'Recorded 1,000+ sessions', href: '/research/vista' },
      { value: '997', label: 'of those sessions in the final VISTA benchmark', evidence: '997 in the final benchmark', href: '/research/vista' },
      { value: '14', label: 'vision-language models VISTA evaluates', evidence: '14 vision-language models evaluated', href: '/research/vista' },
      { value: '6', label: 'sensor streams VISTA gives models as input', evidence: 'six sensor streams used as model inputs', href: '/research/vista' },
      { value: '~30%', label: 'less finger-joint drift from my vector-correction module at UMD', evidence: 'reduced finger-joint drift by ~30%', href: '/research/viopose-tools' },
    ],
  },
  {
    title: 'The products',
    stats: [
      { value: '17,000+', label: 'people who used Ancoda Atlas during the Bhotekoshi flood', evidence: 'Used by 17k+ people during the Bhotekoshi flood', href: '/ancoda/ancoda-atlas' },
      { value: '100+', label: 'languages Atlas writes its news summaries in', evidence: 'AI news summaries in 100+ languages', href: '/ancoda/ancoda-atlas' },
      { value: '20', label: 'doctors using Danta Med, across 2 hospitals', evidence: 'Used by 20 doctors across 2 hospitals', href: '/ancoda/danta-med' },
      { value: '2', label: 'payment service providers using Parichaya AI', evidence: 'by 2 payment service providers', href: '/ancoda/parichaya-ai' },
    ],
  },
  {
    title: 'The road',
    stats: [
      { value: '4', label: 'countries lived in: Nepal, India, the United States and, as a child, Canada', evidence: 'Lived in Canada as a child', href: '/artifacts/journey' },
      { value: '1,000+', label: 'students reached by Kaushala, across 6 schools', evidence: '6 schools and 1,000+ students' },
      { value: '20 km', label: 'hill run with Mira Rai', evidence: '20 km Kathmandu hill run with Mira Rai' },
      { value: 'Rank 1', label: 'Science Olympiad gold, TechFest, IIT Bombay, 2018', evidence: 'Rank 1, Science Olympiad (Gold Medalist)' },
    ],
  },
];

for (const group of statGroups) {
  for (const stat of group.stats) {
    if (!profileSource.includes(stat.evidence)) {
      throw new Error(`stats.ts: "${stat.label}" has no backing text in profile.ts ("${stat.evidence}")`);
    }
  }
}
