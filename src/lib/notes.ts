import { getCollection } from 'astro:content';

/** Published notes, newest first. Drafts never ship. */
export const notes = (await getCollection('notes', ({ data }) => !data.draft)).sort(
  (a, b) => b.data.date.getTime() - a.data.date.getTime(),
);

/** The Notes page, its feed and its links exist only once a note is published. */
export const hasNotes = notes.length > 0;

/** Rough reading time at 220 words a minute. */
export function readingMinutes(body: string | undefined): number {
  const words = (body ?? '').trim().split(/\s+/).filter(Boolean).length;
  return Math.max(1, Math.round(words / 220));
}
