import { withBase } from '../data/nav';
import { ancoda, education, experience, person, products, publications, ventures } from '../content/profile';
import type { Status } from '../lib/status';
import { toBibtex } from './bibtex';

export interface LinkItem {
  label: string;
  href: string;
}

export interface FrameSlot {
  id: string;
  device?: 'laptop' | 'phone' | 'browser';
  url?: string;
}

export interface CatalogItem {
  slug: string;
  href?: string;
  group: 'research' | 'products' | 'policy' | 'ventures';
  title: string;
  oneLine?: string;
  role?: string;
  /** Short label for list rows; falls back to role. */
  rowRole?: string;
  roleNotes?: string[];
  status?: Status;
  statusLabel?: string;
  year?: string;
  summary?: string;
  facts: string[];
  features?: string[];
  recognition?: string[];
  authors?: string[];
  links: LinkItem[];
  frames: FrameSlot[];
  license?: string;
  venue?: string | null;
  when?: string;
  collaborators?: string[];
  devanagari?: string;
  parent?: string;
  bibtex?: string;
  /** Topic tags; set in topicTags below. */
  tags?: string[];
  /** Embedded deck iframe src (Danta Med). */
  deckEmbedUrl?: string;
  deckRepoUrl?: string;
}

/**
 * Topic tags for filtering and search. These describe what each piece of work is
 * about; they are a classification, not claims, so they live here and not in profile.ts.
 */
export const topicTags: Record<string, string[]> = {
  vista: ['egocentric AI', 'wearables', 'accessibility', 'multisensory'],
  'devanagari-tokenizer': ['low-resource NLP', 'Devanagari'],
  'viopose-tools': ['multisensory', 'motion capture', 'music'],
  'trajectory-survey': ['forecasting', 'autonomous driving'],
  'edge-tail-latency': ['edge AI', 'benchmarking'],
  'ai-public-service-nepal': ['AI policy'],
  'danta-med': ['healthcare', 'speech', 'edge AI'],
  'parichaya-ai': ['computer vision', 'identity verification'],
  'ancoda-atlas': ['disaster response', 'open source'],
  'nepali-ocr': ['low-resource NLP', 'Devanagari'],
  drones: ['robotics'],
  kaushala: ['edtech'],
};

/** Every tag in use, most used first. */
export function tagCounts(items: CatalogItem[]): { tag: string; count: number }[] {
  const counts = new Map<string, number>();
  for (const item of items) for (const tag of item.tags ?? []) counts.set(tag, (counts.get(tag) ?? 0) + 1);
  return [...counts].map(([tag, count]) => ({ tag, count })).sort((a, b) => b.count - a.count || a.tag.localeCompare(b.tag));
}

export function tagSlug(tag: string): string {
  return tag.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
}

const founder = person.roles[0];
const fellow = person.roles[1];
const college = education[0];
if (!founder?.note || !fellow || !college) throw new Error('Incomplete profile roles');
const founderRole = `${founder.title}, ${founder.org}`;

function yearIn(value?: string | null): string | undefined {
  return value?.match(/\b20\d{2}\b/)?.[0];
}

function pub(id: string) {
  const found = publications.find((item) => item.id === id);
  if (!found) throw new Error(`Missing publication ${id}`);
  return found;
}

function product(id: string) {
  const found = products.find((item) => item.id === id);
  if (!found) throw new Error(`Missing product ${id}`);
  return found;
}

/** DantaPPT: hash N is the deck slide index (e.g. #8 → LIVE DEMO labeled 08). */
/**
 * The portfolio serves its own copy of the Danta Med deck (public/decks/danta-med/),
 * without the award logo the published DantaPPT root carries. Same deck otherwise.
 */
function dantaPptHref(deckUrl: string, slideIndex: number) {
  const url = deckUrl.includes('siralchemist1.github.io/DantaPPT') ? withBase('/decks/danta-med/') : deckUrl;
  return `${url}#${slideIndex}`;
}

function text(value: string | null | undefined, label: string): string {
  if (!value) throw new Error(`Missing ${label}`);
  return value;
}

function summaryOf(value: object): string | undefined {
  return 'summary' in value && typeof value.summary === 'string' ? value.summary : undefined;
}

function list(value: string[] | undefined): string[] {
  return value ?? [];
}

function experienceOrg(fragment: string) {
  const found = experience.find((item) => item.org.includes(fragment));
  if (!found) throw new Error(`Missing experience ${fragment}`);
  return found;
}

const vistaPub = pub('vista');
const tokenPub = pub('devanagari-tokenizer');
const surveyPub = pub('trajectory-survey');
const policyPub = pub('ai-public-service-nepal');
const edgePub = pub('edge-tail-latency');
const harvard = experienceOrg('Harvard Ophthalmology');
const umd = experienceOrg('UMD Perception');
const dtu = experienceOrg('Delhi Technological');

const vista: CatalogItem = {
  slug: 'vista',
  href: '/research/vista',
  group: 'research',
  title: vistaPub.title,
  oneLine: summaryOf(vistaPub),
  summary: summaryOf(vistaPub),
  role: vistaPub.contribution,
  roleNotes: harvard.bullets,
  status: vistaPub.status,
  statusLabel: vistaPub.statusLabel,
  facts: list(vistaPub.facts),
  authors: vistaPub.authors,
  venue: vistaPub.venue,
  links: [
    { label: 'Read', href: text(vistaPub.projectPage, 'VISTA project') },
    { label: 'arXiv', href: text(vistaPub.arxivUrl, 'VISTA arXiv') },
  ],
  frames: [{ id: 'vista-teaser' }, { id: 'vista-aria' }, { id: 'vista-overview' }],
  bibtex: toBibtex(vistaPub),
};

const tokenizer: CatalogItem = {
  slug: 'devanagari-tokenizer',
  href: '/research/devanagari-tokenizer',
  group: 'research',
  title: tokenPub.title,
  oneLine: summaryOf(tokenPub),
  summary: summaryOf(tokenPub),
  role: tokenPub.contribution,
  status: tokenPub.status,
  statusLabel: tokenPub.statusLabel,
  facts: [],
  authors: tokenPub.authors,
  license: tokenPub.license,
  links: [
    { label: 'Read', href: text('page' in tokenPub ? tokenPub.page : undefined, 'tokenizer page') },
    { label: 'arXiv', href: text(tokenPub.arxivUrl, 'tokenizer arXiv') },
    { label: 'Code', href: text(tokenPub.code, 'tokenizer code') },
    { label: 'Hugging Face', href: text(tokenPub.huggingface, 'tokenizer model') },
  ],
  frames: [{ id: 'tokenizer-teaser' }, { id: 'tokenizer-fig' }, { id: 'tokenizer-card' }],
  bibtex: toBibtex(tokenPub),
};

const viopose: CatalogItem = {
  slug: 'viopose-tools',
  href: '/research/viopose-tools',
  group: 'research',
  title: 'Multisensory sync tools (VioPose)',
  oneLine: summaryOf(umd),
  summary: summaryOf(umd),
  role: `${umd.role}, ${umd.org}`,
  facts: umd.bullets,
  links: [],
  frames: [{ id: 'viopose-rig' }],
};

const trajectory: CatalogItem = {
  slug: 'trajectory-survey',
  href: '/research/trajectory-survey',
  group: 'research',
  title: surveyPub.title,
  oneLine: summaryOf(surveyPub),
  summary: summaryOf(surveyPub),
  role: `${dtu.role}, ${dtu.org}`,
  roleNotes: dtu.bullets,
  status: surveyPub.status,
  statusLabel: surveyPub.statusLabel,
  year: yearIn(surveyPub.venue),
  when: 'date' in surveyPub ? surveyPub.date : undefined,
  venue: surveyPub.venue,
  facts: [],
  authors: surveyPub.authors,
  links: [
    { label: 'Read', href: text('page' in surveyPub ? surveyPub.page : undefined, 'trajectory survey page') },
    { label: 'DOI', href: text(surveyPub.doi ? `https://doi.org/${surveyPub.doi}` : undefined, 'trajectory survey DOI') },
  ],
  frames: [{ id: 'trajectory-cover' }, { id: 'trajectory-fig' }],
  bibtex: toBibtex(surveyPub),
};

const edgeLatency: CatalogItem = {
  slug: 'edge-tail-latency',
  href: '/research/edge-tail-latency',
  group: 'research',
  title: edgePub.title,
  oneLine: summaryOf(edgePub),
  summary: summaryOf(edgePub),
  role: edgePub.contribution,
  status: edgePub.status,
  statusLabel: edgePub.statusLabel,
  year: '2026',
  facts: list(edgePub.facts),
  authors: edgePub.authors,
  links: edgePub.preprintUrl ? [{ label: 'arXiv', href: edgePub.preprintUrl }] : [],
  frames: [{ id: 'edge-teaser' }],
  bibtex: toBibtex(edgePub),
};

const policyPaper: CatalogItem = {
  slug: 'ai-public-service-nepal',
  href: '/research/ai-public-service-nepal',
  group: 'policy',
  title: policyPub.title,
  oneLine: summaryOf(policyPub),
  summary: summaryOf(policyPub),
  role: fellow.title,
  rowRole: fellow.org,
  status: policyPub.status,
  statusLabel: policyPub.statusLabel,
  year: yearIn(policyPub.date),
  when: policyPub.date,
  venue: policyPub.venue,
  facts: [],
  authors: policyPub.authors,
  links: [{ label: 'Talks and policy', href: '/talks' }],
  frames: [{ id: 'policy-cover' }],
  bibtex: toBibtex(policyPub),
};

function ancodaProduct(id: string, frames: FrameSlot[]): CatalogItem {
  const item = product(id);
  const facts = 'facts' in item && item.facts ? item.facts : [];
  const dated = facts.find((fact) => yearIn(fact));
  const summary = 'summary' in item ? item.summary : undefined;
  return {
    slug: item.id,
    href: `/ancoda/${item.id}`,
    group: 'products',
    title: item.name,
    devanagari: 'nameDevanagari' in item ? item.nameDevanagari : undefined,
    parent: 'parent' in item ? item.parent : undefined,
    oneLine: summary,
    summary,
    role: founderRole,
    rowRole: founder.org,
    status: item.status,
    year: yearIn(dated),
    facts,
    features: 'features' in item ? item.features : undefined,
    recognition: 'recognition' in item ? item.recognition : undefined,
    license: 'license' in item ? item.license : undefined,
    links: [
      ...('url' in item && item.url ? [{ label: 'Live', href: item.url }] : []),
      ...('deckUrl' in item && item.deckUrl && 'deckSlide' in item && item.deckSlide
        ? [{ label: 'Product deck', href: dantaPptHref(item.deckUrl, item.deckSlide) }]
        : 'deckUrl' in item && item.deckUrl
          ? [{ label: 'Product deck', href: item.deckUrl }]
          : []),
      ...('deckRepo' in item && item.deckRepo ? [{ label: 'Deck source', href: item.deckRepo }] : []),
      ...('floodUrl' in item && item.floodUrl ? [{ label: 'Bhotekoshi flood', href: item.floodUrl }] : []),
      ...('repo' in item && item.repo ? [{ label: 'Code', href: item.repo }] : []),
    ],
    deckEmbedUrl:
      'deckUrl' in item && item.deckUrl && 'deckSlide' in item && item.deckSlide
        ? dantaPptHref(item.deckUrl, item.deckSlide)
        : undefined,
    deckRepoUrl: 'deckRepo' in item && item.deckRepo ? item.deckRepo : undefined,
    frames,
  };
}

const danta = ancodaProduct('danta-med', [
  { id: 'danta-logo' },
  { id: 'danta-teaser' },
  { id: 'danta-launch' },
  { id: 'danta-promo' },
  { id: 'danta-phone', device: 'phone' },
  { id: 'danta-laptop', device: 'laptop' },
  { id: 'danta-demo' },
]);
danta.links = [
  { label: 'Watch the launch film', href: withBase('/media/danta-med/danta-launch.mp4') },
  ...danta.links,
];
const parichaya = ancodaProduct('parichaya-ai', [
  { id: 'parichaya-logo' },
  { id: 'parichaya-teaser' },
  { id: 'parichaya-launch' },
  { id: 'parichaya-kyc-teaser' },
  { id: 'parichaya-art' },
  { id: 'parichaya-laptop', device: 'laptop' },
  { id: 'parichaya-phone', device: 'phone' },
]);
parichaya.links = [
  { label: 'Watch the launch film', href: withBase('/media/parichaya/parichaya-launch.mp4') },
  ...parichaya.links,
];
const atlasUrl = product('ancoda-atlas');
const atlas = ancodaProduct('ancoda-atlas', [
  { id: 'atlas-cover' },
  { id: 'atlas-teaser' },
  { id: 'atlas-launch' },
  { id: 'atlas-desk' },
  { id: 'atlas-browser', device: 'browser', url: 'floodUrl' in atlasUrl ? atlasUrl.floodUrl : undefined },
  { id: 'atlas-phone', device: 'phone' },
]);
atlas.links = [
  { label: 'Watch the launch film', href: withBase('/media/atlas/atlas-launch.mp4') },
  ...atlas.links,
];

const ocr = product('nepali-ocr');
const drones = product('drones');

export const researchPages: CatalogItem[] = [vista, tokenizer, edgeLatency, viopose, trajectory, policyPaper];
export const productPages: CatalogItem[] = [danta, parichaya, atlas];

export const productRows: CatalogItem[] = [
  danta,
  parichaya,
  atlas,
  { ...tokenizer, status: product('devanagari-tokenizer').status, statusLabel: undefined, group: 'products' },
  {
    slug: ocr.id,
    group: 'products',
    title: ocr.name,
    oneLine: ocr.summary,
    summary: ocr.summary,
    status: ocr.status,
    facts: [],
    links: [],
    frames: [],
  },
  {
    slug: drones.id,
    group: 'products',
    title: drones.name,
    oneLine: drones.summary,
    summary: drones.summary,
    status: drones.status,
    facts: [],
    links: [],
    frames: [],
  },
];

export const ventureRows: CatalogItem[] = ventures.map((item) => ({
  slug: item.name.toLowerCase().replace(/\s+/g, '-'),
  group: 'ventures' as const,
  title: item.name,
  oneLine: item.summary,
  summary: item.summary,
  role: 'role' in item ? item.role : undefined,
  year: 'year' in item ? item.year : undefined,
  facts: [],
  links: [],
  frames: [],
}));

export const selected: CatalogItem[] = [vista, tokenizer, danta, atlas, parichaya];
export const papers: CatalogItem[] = [vista, tokenizer, edgeLatency, trajectory, policyPaper];

export function findPage(slug: string, list: CatalogItem[]): CatalogItem {
  const found = list.find((item) => item.slug === slug);
  if (!found) throw new Error(`Unknown page ${slug}`);
  return found;
}

export function neighbors(list: CatalogItem[], slug: string) {
  const index = list.findIndex((item) => item.slug === slug);
  const prev = list[index - 1];
  const next = list[index + 1];
  return {
    prev: prev?.href ? { href: prev.href, title: prev.title } : undefined,
    next: next?.href ? { href: next.href, title: next.title } : undefined,
  };
}

export const lenses: { slug: string; label: string; links: { title: string; href: string }[] }[] = [
  {
    slug: 'media-lab',
    label: 'MIT Media Lab',
    links: [vista, viopose, tokenizer, danta, atlas].map((item) => ({
      title: item.title,
      href: item.href ?? '/',
    })),
  },
  {
    slug: 'tpp',
    label: 'MIT TPP',
    links: [
      { title: policyPaper.title, href: policyPaper.href ?? '/' },
      { title: 'Talks', href: '/talks' },
      { title: atlas.title, href: atlas.href ?? '/' },
      { title: danta.title, href: danta.href ?? '/' },
      { title: ancoda.legalName, href: '/ancoda' },
    ],
  },
  {
    slug: 'stanford-ee',
    label: 'Stanford MS EE',
    links: [vista, viopose, tokenizer, danta].map((item) => ({
      title: item.title,
      href: item.href ?? '/',
    })),
  },
  {
    slug: 'sydney',
    label: 'University of Sydney',
    links: [vista, tokenizer, trajectory, atlas].map((item) => ({
      title: item.title,
      href: item.href ?? '/',
    })),
  },
];

export const heroMeta = [
  `${founder.title}, ${founder.org}`,
  `${fellow.title}, ${fellow.org}`,
  `${college.degree}, ${college.school}`,
];

export const nowLines = [
  `${founder.note.split('.')[0]}.`,
  `VISTA: ${vista.statusLabel}.`,
  `${fellow.title}, ${fellow.org}.`,
];

export const routes = [
  '/',
  '/research',
  ...researchPages.map((item) => item.href),
  '/ancoda',
  ...productPages.map((item) => item.href),
  '/artifacts',
  '/artifacts/tokenizer',
  '/artifacts/journey',
  '/publications',
  '/education',
  '/experience',
  '/talks',
  '/about',
  // Lens pages ship once src/content/lenses/<slug>.mdx exists.
  '/for/media-lab',
  '/cv',
  '/stats',
  '/colophon',
].filter((href): href is string => Boolean(href));

// Attach topic tags to every catalog item, wherever it is listed.
for (const item of [...researchPages, ...productPages, ...productRows, ...ventureRows]) {
  item.tags ??= topicTags[item.slug];
}
