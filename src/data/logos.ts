/**
 * Official logo files in public/logos, used unaltered.
 * Sized for the page from the institution's own file. Nothing here is drawn or recolored.
 * A name with no match stays as text.
 */
export interface OrgMark {
  /** Substring of the school, organization, or note. */
  match: string;
  src: string;
  /** Cap on the rendered height, in px. */
  height: number;
}

export const orgMarks: OrgMark[] = [
  { match: 'Ancoda Labs', src: '/logos/ancoda-wordmark.svg', height: 16 },
  { match: 'University of Maryland', src: '/logos/umd.png', height: 22 },
  { match: 'UMD Perception', src: '/logos/umd.png', height: 22 },
  { match: 'Delhi Technological', src: '/logos/dtu.png', height: 34 },
  { match: 'Harvard', src: '/logos/harvard.png', height: 36 },
  { match: 'ICCR', src: '/logos/iccr.png', height: 32 },
  { match: 'Policy Research Institute', src: '/logos/pri.png', height: 34 },
  { match: 'Nepal Electricity Authority', src: '/logos/nea.png', height: 22 },
];

/** Kept so older call sites can resolve Ancoda's wordmark by exact name. */
export const orgLogos: Record<string, string> = Object.fromEntries(
  orgMarks.filter((mark) => mark.match === 'Ancoda Labs').map((mark) => [mark.match, mark.src]),
);

export function marksFor(name: string): OrgMark[] {
  return orgMarks.filter((mark) => name.includes(mark.match));
}
