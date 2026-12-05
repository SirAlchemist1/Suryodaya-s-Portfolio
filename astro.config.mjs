// @ts-check
import { readdir, readFile, rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import react from '@astrojs/react';
import sitemap from '@astrojs/sitemap';
import tailwindcss from '@tailwindcss/vite';

/**
 * GitHub Pages serves this repo at /Suryodaya-s-Portfolio/, not at the domain root.
 * Set GITHUB_PAGES=true for that build. Local dev and the suryodaya.dev build stay at /.
 */
const pagesBase = process.env.GITHUB_PAGES === 'true' ? '/Suryodaya-s-Portfolio' : '';

/**
 * Astro prefixes the assets it emits. Links written in pages stay root-relative,
 * so on the Pages build those attributes get the repository prefix too.
 * @param {string} html
 */
function prefixPublishedUrls(html) {
  const name = pagesBase.slice(1);
  return html.replace(/(\s(?:href|src|poster|action)=["'])\/(?!\/)/g, (match, prefix, offset) => {
    const rest = html.slice(offset + match.length);
    if (rest.startsWith(`${name}/`) || rest.startsWith(`${name}"`) || rest.startsWith(`${name}'`)) return match;
    return `${prefix}${pagesBase}/`;
  });
}

/**
 * @param {string} dir
 */
async function prefixHtmlFiles(dir) {
  const entries = await readdir(dir, { withFileTypes: true });
  await Promise.all(entries.map(async (entry) => {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) {
      await prefixHtmlFiles(path);
      return;
    }
    if (!entry.name.endsWith('.html')) return;
    const html = await readFile(path, 'utf8');
    const next = prefixPublishedUrls(html);
    if (next !== html) await writeFile(path, next);
  }));
}

/** /styleguide and /dev/* exist for local review. They are removed from the production build. */
function devOnlyPages() {
  return {
    name: 'dev-only-pages',
    hooks: {
      'astro:build:done':
        /** @param {{ dir: URL }} options */
        async (options) => {
        const { dir } = options;
        await rm(new URL('styleguide/', dir), { recursive: true, force: true });
        await rm(new URL('dev/', dir), { recursive: true, force: true });
        if (pagesBase) await prefixHtmlFiles(fileURLToPath(dir));
      },
    },
  };
}

export default defineConfig({
  site: pagesBase ? 'https://siralchemist1.github.io' : 'https://suryodaya.dev',
  base: pagesBase || undefined,
  output: 'static',
  integrations: [
    mdx(),
    react(),
    devOnlyPages(),
    sitemap({
      filter: (page) => !page.includes('/styleguide') && !page.includes('/dev'),
    }),
  ],
  vite: {
    plugins: [tailwindcss()],
  },
});
