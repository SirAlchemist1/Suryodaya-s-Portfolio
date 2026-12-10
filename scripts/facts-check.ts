import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';

function htmlFiles(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) return htmlFiles(path);
    // dist/decks holds copied slide decks (the Danta Med deck names Sushant as CEO), not site pages.
    if (path.includes('/decks/')) return [];
    return path.endsWith('.html') ? [path] : [];
  });
}

const banned = [
  'co-founder of ancoda',
  'accepted at cvpr',
  'to appear',
  'himalayaai',
  'samriddhi',
  'never leaves the hospital',
  'winner',
  'vio-ddsp',
  'advised the prime minister',
  'preview:',
  'drop file at',
];

let failed = false;
for (const path of ['dist/styleguide', 'dist/dev']) {
  if (existsSync(path)) {
    console.error(`${path} is in the production build`);
    failed = true;
  }
}
for (const file of htmlFiles('dist')) {
  const text = readFileSync(file, 'utf8')
    .replace(/<[^>]+>/g, ' ')
    .replace(/\s+/g, ' ')
    .toLowerCase();
  // Whole word only: script code contains words like "instanceof".
  if (/\bceo\b/.test(text.replaceAll('stepped down as ceo', ''))) {
    console.error(`${file}: CEO outside “stepped down as CEO”`);
    failed = true;
  }
  if (text.includes('todo_suryodaya')) {
    console.error(`${file}: TODO chip in production HTML`);
    failed = true;
  }
  for (const phrase of banned) {
    if (text.includes(phrase)) {
      console.error(`${file}: ${phrase}`);
      failed = true;
    }
  }
}

if (failed) process.exit(1);
console.log('facts:check passed');
