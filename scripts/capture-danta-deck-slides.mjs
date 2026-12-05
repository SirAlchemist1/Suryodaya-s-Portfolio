/**
 * Capture DantaPPT slides 07–10 (USERBASE through TEAM; host hash #8–#11) with ICT hidden.
 * One-off asset build; run: node scripts/capture-danta-deck-slides.mjs
 */
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { chromium } from '@playwright/test';

const URL = 'https://siralchemist1.github.io/DantaPPT/?v=2';
const OUT = join(import.meta.dirname, '../public/media/danta-med/deck-capture');
const SLIDE_KEYS = ['8', '9', '0']; // #8→07 USERBASE; then 08 demo, 09 proof; call page.go(10) for slide 10 TEAM

mkdirSync(OUT, { recursive: true });

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
await page.goto(URL, { waitUntil: 'domcontentloaded', timeout: 120_000 });
await page.addStyleTag({ content: '.ict{display:none!important}' });
await page.waitForSelector('.slide.on', { timeout: 120_000 });
await page.waitForTimeout(2000);

let i = 0;
for (const key of SLIDE_KEYS) {
  await page.keyboard.press(key);
  await page.waitForTimeout(900);
  const active = await page.locator('.slide.on').getAttribute('id');
  if (key === '9') {
    for (let step = 0; step < 4; step++) {
      await page.keyboard.press(' ');
      await page.waitForTimeout(1200);
    }
  }
  await page.waitForTimeout(600);
  await page.screenshot({ path: join(OUT, `slide-${++i}.png`), fullPage: false });
  console.log(`captured slide key ${key} -> ${active} -> slide-${i}.png`);
}

await browser.close();
console.log(`wrote ${SLIDE_KEYS.length} frames to ${OUT}`);