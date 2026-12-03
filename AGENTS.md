# AGENTS.md — Suryodaya Bikram Shahi portfolio

## Project

Personal research-founder portfolio supporting grad/fellowship applications (MIT Media Lab, MIT TPP, Stanford EE, Sydney). Astro 7 (static) + TypeScript strict + Tailwind CSS v4 + MDX + React islands with `motion`. pnpm. Deploy: Vercel.

## Commands

- dev: `pnpm dev`, or in background mode `astro dev --background` (manage with `astro dev stop`, `astro dev status`, `astro dev logs`)
- build: `pnpm build` · types: `pnpm check` · lint: `pnpm lint` · format: `pnpm format`
- contrast: `pnpm contrast` (WCAG AA for every token pair in both themes)
- facts: `pnpm facts:check` (Phase 2) · test: `pnpm test` (Playwright + axe, Phase 2)

## Layout

- `src/styles/tokens.css` design tokens (parsed by `scripts/contrast.ts`) · `src/styles/global.css` Tailwind theme + base
- `src/layouts/BaseLayout.astro` notebook shell · `src/components/shell/` rail, mobile bar, theme toggle
- `src/components/` primitives: StatusChip, MediaSlot, LogoSlot, TodoChip, DeviceFrame, HexPrism
- `src/content/profile.ts` single source of facts (Phase 2) · `src/data/` site config and nav (no facts)
- `/styleguide` shows every token and primitive (noindex)

## Workflow

- Use Plan Mode for every phase and any change touching >3 files; wait for "approved".
- One phase at a time; end each phase with its SELF-CHECK as a checklist.
- Prefer editing existing files; keep components < 200 lines. Static `.astro` by default; React islands only for real interactivity.

## Facts (non-negotiable)

- `src/content/profile.ts` is the ONLY source of facts. Never invent metrics, users, awards, quotes, affiliations, dates, co-authors.
- Ancoda: he is "Founder" and "Executive Chairman" — never "CEO", never "co-founder".
- VISTA = "under review, CVPR 2027" (never accepted). Tokenizer paper venue = TBD.
- No VioPose/Vio-DDSP paper. Only 4 publications exist.
- Danta Med awards = "finalist/nominee" only. Never "patient data never leaves the hospital".
- Tarka = Ancoda's strategic compute partner only. Never mention HimalayaAI Labs or Samriddhi.
- OCR = coming soon; drones = exploration; TinyACE = in progress.
- No email/phone unless present in profile.ts.

## Logos

- Never draw, trace, recolor, or AI-generate logos. Missing official file → `<LogoSlot>` "LOGO: <org> — drop official SVG here".
- Institutions render as text by default (Harvard, MEE, HMS, UMD, DTU, ICCR, PRI, NRB, Springer, CVPR, IEEE).
- arXiv/GitHub/HF logos only as links to his pages; NVIDIA Inception badge only per NVIDIA rules on /ancoda.

## Design

- Field Notebook system: obsidian/paper bg, emerald accent, Instrument Serif + IBM Plex Sans (+ Plex Sans Devanagari, Noto Serif Devanagari) + IBM Plex Mono, all self-hosted via @fontsource.
- Motion 120–280ms ease-out; respect prefers-reduced-motion; no parallax, no cursor effects, no autoplay with sound.
- Lists over cards; hairlines over boxes; one hex-prism motif (mark, hero, dividers).

## Git

- Commits authored only by the repo owner (SirAlchemist1). Do NOT add "Co-authored-by", "Generated with", or any agent attribution to commits, PRs, code comments, or the site.
- Conventional commits: feat:, fix:, chore:, content:.

## Documentation

- Astro docs: https://docs.astro.build — routing, components, framework components, content collections, styling.
