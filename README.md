# Suryodaya Bikram Shahi

Personal research site. Astro, TypeScript, Tailwind CSS, MDX.

```bash
pnpm install
pnpm dev
pnpm build
pnpm check
pnpm facts:check
pnpm contrast
pnpm test
```

Facts live only in `src/content/profile.ts`. Everything else reads from it.

## Adding things

- **A picture:** put the file in `public/media/`, then add it to `src/content/media.ts`. `/dev/media` (dev only) lists every slot and whether it has a file.
- **An artifact:** add the picture as above, then an entry in `src/content/artifacts.ts`. It appears on `/artifacts` and in search.
- **A note:** copy `src/content/notes/_template.mdx` to a new name without the underscore, write it, and set `draft: false`. The Notes page, its RSS feed and the footer link appear with the first published note.
- **A number on `/stats`:** add the fact to `profile.ts` first, then the stat to `src/content/stats.ts` with the exact text that backs it.
- **A designed CV PDF:** save it as `public/cv/Suryodaya_Shahi_CV.pdf`. The web CV at `/cv` already prints to PDF.

The previous static site is in `legacy/`.
