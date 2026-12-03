// @ts-check
import { rm } from 'node:fs/promises';
import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import react from '@astrojs/react';
import sitemap from '@astrojs/sitemap';
import tailwindcss from '@tailwindcss/vite';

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
      },
    },
  };
}

export default defineConfig({
  site: 'https://suryodaya.dev',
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
