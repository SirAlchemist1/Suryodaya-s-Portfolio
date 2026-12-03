import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: 'tests',
  fullyParallel: false,
  workers: 1,
  use: { baseURL: 'http://127.0.0.1:4321' },
  webServer: {
    command: 'pnpm build && pnpm preview --host 127.0.0.1 --port 4321',
    port: 4321,
    reuseExistingServer: false,
    timeout: 180000,
  },
});
