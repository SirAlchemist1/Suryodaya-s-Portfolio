import { expect, test } from '@playwright/test';
import { routes } from '../src/lib/catalog';

test('every route responds', async ({ page }) => {
  for (const route of routes) {
    const response = await page.goto(route);
    expect(response?.status(), route).toBeLessThan(400);
    const body = page.locator('body');
    await expect(body, route).not.toContainText('TODO_SURYODAYA');
    await expect(body, route).not.toContainText('PREVIEW:');
    await expect(body, route).not.toContainText('drop file at');
  }
});

test('dev pages are not published', async ({ page }) => {
  for (const route of ['/styleguide', '/dev/media']) {
    const response = await page.goto(route);
    expect(response?.status(), route).toBe(404);
  }
});

test('VISTA stays under review', async ({ page }) => {
  for (const route of ['/', '/research', '/research/vista', '/publications']) {
    await page.goto(route);
    await expect(page.locator('body')).toContainText('Under review');
    await expect(page.locator('body')).not.toContainText(/accepted at CVPR/i);
  }
});
