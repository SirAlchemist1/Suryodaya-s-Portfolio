import { artifacts } from '../content/artifacts';
import { person } from '../content/profile';
import { productPages, productRows, researchPages, ventureRows } from './catalog';
import { notes } from './notes';

export interface SearchEntry {
  title: string;
  /** What kind of thing it is, shown beside the title. */
  kind: string;
  href: string;
  /** Extra words that should find this entry. */
  text: string;
}

const pages: SearchEntry[] = [
  { title: 'Home', kind: 'Page', href: '/', text: person.oneLiner },
  { title: 'Work', kind: 'Page', href: '/research', text: 'research products policy ventures projects' },
  { title: 'Ancoda Labs', kind: 'Page', href: '/ancoda', text: 'company founder team mission products coverage press techpana fortune nepal conclave' },
  { title: 'Coverage', kind: 'Page', href: '/about#coverage', text: 'media coverage press techpana fortune nepal digital conclave devanagari tokenizer damaru gaming valorant vcc esports' },
  { title: 'Artifacts', kind: 'Page', href: '/artifacts', text: 'demos photos figures gallery playground' },
  { title: 'Publications', kind: 'Page', href: '/publications', text: 'papers bibtex arxiv springer' },
  { title: 'Education', kind: 'Page', href: '/education', text: 'university maryland dtu harvard degree ms btech scholarship' },
  { title: 'Experience', kind: 'Page', href: '/experience', text: 'ancoda harvard umd dtu macquarie enememe pri nepal electricity authority research intern fellow damaru gaming valorant vcc esports kaushala' },
  { title: 'Damaru Gaming VCC coverage', kind: 'Page', href: '/about#coverage', text: 'damaru gaming valorant conquerors championship nepal bhutan vcc esports liquipedia vlr sportskeeda' },
  { title: 'About', kind: 'Page', href: '/about', text: 'biography education experience awards' },
  { title: 'CV', kind: 'Page', href: '/cv', text: 'resume curriculum vitae print pdf experience education' },
  { title: 'By the numbers', kind: 'Page', href: '/stats', text: 'stats numbers figures' },
  { title: 'Talks and policy', kind: 'Page', href: '/talks', text: 'talks workshop keynote policy fellowship' },
  { title: 'Portfolio for the MIT Media Lab', kind: 'Page', href: '/for/media-lab', text: 'mit media lab application portfolio' },
];

const seen = new Set<string>();
const work: SearchEntry[] = [...researchPages, ...productPages, ...productRows, ...ventureRows]
  .filter((item) => {
    const key = item.href ?? item.slug;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  })
  .map((item) => ({
    title: item.title,
    kind: item.group === 'research' ? 'Research' : item.group === 'products' ? 'Product' : item.group === 'policy' ? 'Policy' : 'Venture',
    href: item.href ?? `/research#${item.slug}`,
    text: [item.oneLine, item.summary, item.devanagari, ...(item.tags ?? [])].filter(Boolean).join(' '),
  }));

const things: SearchEntry[] = artifacts.map((artifact) => ({
  title: artifact.title,
  kind: 'Artifact',
  href: artifact.href.startsWith('http') ? '/artifacts' : artifact.href,
  text: [artifact.caption, ...artifact.tags].join(' '),
}));

const writing: SearchEntry[] = notes.map((note) => ({
  title: note.data.title,
  kind: 'Note',
  href: `/notes/${note.id}`,
  text: [note.data.summary, ...note.data.tags].join(' '),
}));

export const searchIndex: SearchEntry[] = [...pages, ...work, ...things, ...writing];
