import { readFileSync } from 'node:fs';
import { checkTokens } from '../src/lib/contrast.ts';

const css = readFileSync(new URL('../src/styles/tokens.css', import.meta.url), 'utf8');
const results = checkTokens(css);
console.table(results);
const failures = results.filter((result) => !result.pass);
if (failures.length) {
  console.error(`${failures.length} pair(s) below WCAG AA.`);
  process.exit(1);
}
console.log(`All ${results.length} pairs meet WCAG AA.`);
