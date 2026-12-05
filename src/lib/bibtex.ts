import type { publications } from '../content/profile';

type Pub = (typeof publications)[number];

function field(name: string, value: string | null | undefined): string | undefined {
  if (!value) return undefined;
  return `  ${name} = {${value}}`;
}

/** BibTeX built only from publication fields. Under-review entries are a note, not a proceedings paper. */
export function toBibtex(pub: Pub): string {
  const notes: string[] = [];
  if (pub.status === 'under-review' || pub.status === 'preprint' || pub.status === 'policy-report') {
    notes.push(pub.statusLabel);
  }
  if ('date' in pub && pub.date) notes.push(pub.date);
  if ('license' in pub && pub.license) notes.push(pub.license);

  const lines = [
    field('title', pub.title),
    field('author', pub.authors?.join(' and ')),
    pub.status === 'published' ? field('howpublished', pub.venue) : undefined,
    'arxiv' in pub ? field('eprint', pub.arxiv) : undefined,
    'arxiv' in pub && pub.arxiv ? field('archiveprefix', 'arXiv') : undefined,
    'arxivUrl' in pub ? field('url', pub.arxivUrl) : undefined,
    !('arxivUrl' in pub) && 'page' in pub ? field('url', pub.page) : undefined,
    'doi' in pub ? field('doi', pub.doi) : undefined,
    field('note', notes.join('. ')),
  ].filter((line): line is string => Boolean(line));

  return `@misc{${pub.id.replace(/[^a-z0-9]/gi, '')},\n${lines.join(',\n')},\n}`;
}
