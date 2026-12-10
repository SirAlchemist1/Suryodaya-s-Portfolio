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
- Do not draw, trace, or generate logos. Use an official file from `public/logos`, unaltered. Without one, the name stays as text.

## Design (paper and ink)

The site reads like a printed page. Keep it that way unless Suryodaya asks for a change.

- Two themes in `src/styles/tokens.css`: paper by day (`#f6f5f1` paper, `#1c201e` ink) and the same page at night (`:root[data-theme='dark']`). The dock's theme button cycles system, light and dark. Ancoda emerald is the only colour, for links and status marks. Run `pnpm contrast` after any colour change; it checks both themes.
- Type: Newsreader (variable, optical sizes) for everything; Noto Serif Devanagari for Nepali; IBM Plex Mono only for BibTeX and code points.
- Section headings are small italic text over a hairline. No all-caps labels, no monospace labels, no 01/02/03 numbering (except real sequences, like the journey's stops), no arrows appended to links.
- Status is a coloured dot plus italic text (`StatusChip`). Work lists use `WorkRow`: text left, a fixed 16:10 thumbnail right, topic tags below.
- Pictures are real: photos and figures from the work in `public/media/`. Logos and wordmarks are marked `brand: true` in `src/content/media.ts` and never stand in for a picture of the work.
- The home page is two columns on wide screens: the text, and a wall of pictures from the work. On phones the wall becomes a swipeable strip under the intro.
- Content width is 660px; the home, Artifacts and journey pages may use up to 1240px.
- Avoid Tailwind utility names as component class names (`grid`, `flex`, `hidden`, `block`, `table`…): Tailwind generates those utilities and they override scoped styles.

## Site features and where their content lives

- Dock (`Dock.astro`): main navigation, profiles, search and theme. It is the main navigation on every page.
- Search (`SearchPalette.astro`, ⌘K or /): indexes pages, work, artifacts and notes from `src/lib/search.ts`.
- Topic tags: `topicTags` in `src/lib/catalog.ts`. `/research?topic=<slug>` filters by tag.
- Artifacts: `src/content/artifacts.ts`. To add one, put the file in `public/media/`, register it in `media.ts`, then add an entry. Demos live in `src/pages/artifacts/`.
- Passport stamps: `src/content/stamps.ts`. A page gives its stamp when visited; demos dispatch `new CustomEvent('stamp', { detail: id })`.
- Stats (`/stats`): `src/content/stats.ts`. Every number must name the exact text in `profile.ts` that states it; the build fails otherwise.
- CV (`/cv`) and `/resume.json` are built from `profile.ts`. The CV page prints cleanly to PDF.
- Notes: MDX files in `src/content/notes/` (copy `_template.mdx`). The Notes page, RSS feed and footer link appear only once a note is published.

## Git

Commits are authored by SirAlchemist1. No "Co-authored-by" or "Generated with" trailers.

## ASCII layer

- `src/scripts/ascii.ts` redraws pictures on a canvas over the real `<img>`: `glyph` (the middle becomes characters spelling the work's words), `dots` (cobalt halftone), `pixel` (four-tone blocks) and `erode` (paper squares eat the edges). Wall, artifact and media-slot images are picked up automatically and the modes rotate; figures that are mostly white always erode, so their labels stay readable.
- Moving loops (glyph flicker, glyph rain, the dotted wordmark band) stop with the footer's Pause motion button (WCAG 2.2.2) and under reduced motion. Headings never animate in.
- Choose a mode with `data-ascii="glyph|dots|pixel|erode"` on an image or its parent, set the characters with `data-glyphs="…"` on a parent, or opt out with `data-no-ascii`.
- Hover or focus shows the photo. Reduced motion keeps frames still. Print and no-JS show the real image.
- Cobalt (`--cobalt`) is the ink for links, dots and glyphs; emerald is kept for Ancoda Labs. Italic text in the body face renders in IBM Plex Mono (see `src/styles/ascii.css`), which is how labels read as terminal output.
