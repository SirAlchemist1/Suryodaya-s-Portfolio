import { expect, test } from '@playwright/test';
import { routes } from '../src/lib/catalog';

test('every route responds', async ({ page }) => {
  for (const route of routes) {
    const response = await page.goto(route);
    expect(response?.status(), route).toBeLessThan(400);
    await expect(page.locator('body'), route).not.toContainText('TODO_SURYODAYA');
  }
});

test('VISTA stays under review', async ({ page }) => {
  for (const route of ['/', '/research', '/research/vista', '/publications']) {
    await page.goto(route);
    await expect(page.locator('body')).toContainText('Under review');
    await expect(page.locator('body')).not.toContainText(/accepted at CVPR/i);
  }
});
