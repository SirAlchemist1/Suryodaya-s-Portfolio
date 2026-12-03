# AGENTS.md — Suryodaya Bikram Shahi portfolio

Personal research-founder portfolio. Astro (static) + TypeScript strict + Tailwind CSS + MDX. pnpm.

## Commands

- dev: `pnpm dev`
- build: `pnpm build`
- types: `pnpm check`
- contrast: `pnpm contrast`
- facts: `pnpm facts:check`
- test: `pnpm test` (Playwright smoke; production build must not contain TODO chips)

## Facts

`src/content/profile.ts` is the only source of facts. Do not invent metrics, users, awards, quotes, affiliations, dates, or co-authors.

- Ancoda: "Founder" and "Executive Chairman". Never "CEO" except the recorded line "Stepped down as CEO". Never "co-founder" of Ancoda.
- VISTA is "under review, CVPR 2027". The tokenizer paper venue is TBD.
- Only the four publications in profile.ts exist. No VioPose paper.
- Danta Med recognition is finalist/nominee only.
- Tarka is a strategic compute partner. Do not mention HimalayaAI Labs or Samriddhi.
- Missing facts use `TodoChip` (dev only). Missing media uses `MediaSlot` with no invented image.
- Do not draw, trace, or generate logos. Institutions stay as text.

## Git

Commits are authored by SirAlchemist1. No "Co-authored-by" or "Generated with" trailers.
