/** RSS feed for notes, at /notes/rss.xml. It exists only once a note is published. */
import type { APIRoute } from 'astro';
import { site } from '../../data/site';
import { notes } from '../../lib/notes';

export function getStaticPaths() {
  return notes.length > 0 ? [{ params: { feed: 'rss.xml' } }] : [];
}

const escape = (value: string) =>
  value.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

export const GET: APIRoute = ({ site: base }) => {
  const origin = (base ?? new URL(site.url)).toString().replace(/\/$/, '');
  const root = `${origin}${import.meta.env.BASE_URL.replace(/\/$/, '')}`;
  const items = notes
    .map(
      (note) => `    <item>
      <title>${escape(note.data.title)}</title>
      <link>${root}/notes/${note.id}</link>
      <guid>${root}/notes/${note.id}</guid>
      <pubDate>${note.data.date.toUTCString()}</pubDate>
      <description>${escape(note.data.summary)}</description>
    </item>`,
    )
    .join('\n');
  const xml = `<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>${escape(site.title)}: Notes</title>
    <link>${root}/notes</link>
    <description>Short notes on the work.</description>
${items}
  </channel>
</rss>
`;
  return new Response(xml, { headers: { 'Content-Type': 'application/rss+xml; charset=utf-8' } });
};
