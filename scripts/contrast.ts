import { readFileSync } from 'node:fs';
import { checkAll } from '../src/lib/contrast.ts';

const css = readFileSync(new URL('../src/styles/tokens.css', import.meta.url), 'utf8');
const results = checkAll(css);

const rows = results.map((r) => ({
  theme: r.theme,
  pair: `${r.fg} on ${r.bg}`,
  colors: `${r.fgHex} / ${r.bgHex}`,
  ratio: r.ratio.toFixed(2),
  min: r.min,
  result: r.pass ? 'PASS' : 'FAIL',
  use: r.use,
}));
console.table(rows);

const failures = results.filter((r) => !r.pass);
if (failures.length) {
  console.error(`\n${failures.length} pair(s) below WCAG AA.`);
  process.exit(1);
}
console.log(`\nAll ${results.length} pairs meet WCAG AA.`);
