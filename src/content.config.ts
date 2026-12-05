import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';

const entries = defineCollection({
  loader: glob({ pattern: '**/*.mdx', base: './src/content/entries' }),
  schema: z.object({
    id: z.string(),
    summary: z.string().optional(),
  }),
});

const lenses = defineCollection({
  loader: glob({ pattern: '**/*.mdx', base: './src/content/lenses' }),
  schema: z.object({
    program: z.string(),
    heading: z.string(),
    statement: z.string(),
    intro: z.string(),
    projects: z.array(z.object({ slug: z.string(), role: z.string(), text: z.string() })),
  }),
});

/** Notes: short write-ups in the user's own words. Files starting with _ are ignored. */
const notes = defineCollection({
  loader: glob({ pattern: '**/[^_]*.mdx', base: './src/content/notes' }),
  schema: z.object({
    title: z.string(),
    date: z.coerce.date(),
    summary: z.string(),
    tags: z.array(z.string()).default([]),
    draft: z.boolean().default(false),
  }),
});

export const collections = { entries, lenses, notes };
