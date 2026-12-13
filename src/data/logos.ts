/**
 * Official logo files in public/logos, used unaltered.
 * Sized for the page from the institution's own file. Nothing here is drawn or recolored.
 * A name with no match stays as text.
 */
export interface OrgMark {
  /** Substring of the school, organization, or note. */
  match: string;
  src: string;
  /** Round plate for a seal or icon. Wide plate for a horizontal wordmark, shown whole. */
  frame: 'round' | 'wide';
}

export const orgMarks: OrgMark[] = [
  { match: 'Ancoda Labs', src: '/logos/ancoda-logo.jpg', frame: 'round' },
  { match: 'Kaushala', src: '/logos/kaushala-logo.jpg', frame: 'round' },
  { match: 'Damaru Gaming', src: '/logos/damaru-logo.jpg', frame: 'round' },
  { match: 'Danta Med', src: '/logos/danta.svg', frame: 'round' },
  { match: 'Parichaya AI', src: '/logos/parichaya.svg', frame: 'round' },
  { match: 'Ancoda Atlas', src: '/logos/atlas-black.png', frame: 'wide' },
  { match: 'University of Maryland', src: '/logos/umd.webp', frame: 'round' },
  { match: 'UMD Perception', src: '/logos/umd.webp', frame: 'round' },
  { match: 'Delhi Technological', src: '/logos/dtu.png', frame: 'round' },
  { match: 'Harvard', src: '/logos/harvard.png', frame: 'round' },
  { match: 'ICCR', src: '/logos/iccr.png', frame: 'wide' },
  { match: 'Policy Research Institute', src: '/logos/pri.png', frame: 'round' },
  { match: 'Perplexity', src: '/logos/perplexity.svg', frame: 'round' },
  { match: 'Nepal Electricity Authority', src: '/logos/nea.png', frame: 'wide' },
  { match: 'Macquarie University', src: '/logos/macquarie.png', frame: 'round' },
  { match: 'UMBC', src: '/logos/umbc.png', frame: 'wide' },
];

/** Kept so older call sites can resolve Ancoda's wordmark by exact name. */
export const orgLogos: Record<string, string> = Object.fromEntries(
  orgMarks.filter((mark) => mark.match === 'Ancoda Labs').map((mark) => [mark.match, mark.src]),
);

export function marksFor(name: string): OrgMark[] {
  return orgMarks.filter((mark) => name.includes(mark.match));
}

/** One mark per row — prefers the longest matching name so wide marks beat accidental substrings. */
export function primaryMark(name: string): OrgMark | undefined {
  const matches = marksFor(name);
  if (!matches.length) return undefined;
  return matches.reduce((best, mark) => (mark.match.length > best.match.length ? mark : best));
}
