import { cpSync, existsSync } from 'node:fs';
import { basename } from 'node:path';
import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [
    react(),
    {
      name: 'copy-public-without-python-cache',
      // Vite's built-in public copy has no filter. Respect builds that opt out.
      apply: (config, { command }) => command === 'build' && config.build?.copyPublicDir !== false,
      config: () => ({ build: { copyPublicDir: false } }),
      generateBundle({ dir }, _bundle, isWrite) {
        const { publicDir } = this.environment.config;
        if (!isWrite || !dir || !publicDir || !existsSync(publicDir)) return;
        cpSync(publicDir, dir, {
          recursive: true,
          dereference: true,
          filter: path => basename(path) !== '__pycache__' && !path.endsWith('.pyc'),
        });
      },
    },
  ],
  base: process.env.OVB_BASE ?? '/open-vision-builder/',
  worker: { format: 'es' },
  test: { include: ['tests/**/*.test.ts'], testTimeout: 30_000 },
  build: { target: 'es2022', license: { fileName: 'THIRD_PARTY_LICENSES.md' } },
});
