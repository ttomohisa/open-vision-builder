import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { build } from 'vite';
import { expect, it } from 'vitest';

it('ships the Python kit without bytecode and leaves the source tree intact', async ({ onTestFinished }) => {
  const root = mkdtempSync(join(tmpdir(), 'ovb-static-'));
  onTestFinished(() => rmSync(root, { recursive: true, force: true }));
  const kit = join(root, 'public', 'kit');
  mkdirSync(join(kit, '__pycache__'), { recursive: true });
  writeFileSync(join(root, 'index.html'), '<main></main>');
  const files = ['DETECTION_README.txt', 'README.txt', 'detect.py', 'predict.py'];
  const caches = ['__pycache__/predict.cpython-312.pyc', 'detect.pyc'];
  for (const file of [...files, ...caches]) writeFileSync(join(kit, file), file);

  const config = { root, configFile: resolve('vite.config.ts'), logLevel: 'silent' as const };
  await build(config);
  const output = join(root, 'dist', 'kit');
  expect(readdirSync(output).sort()).toEqual(files);
  for (const file of files) expect(readFileSync(join(output, file), 'utf8')).toBe(file);
  for (const file of caches) expect(readFileSync(join(kit, file), 'utf8')).toBe(file);

  await build({ ...config, build: { outDir: 'no-public', copyPublicDir: false } });
  expect(readdirSync(join(root, 'no-public'))).not.toContain('kit');
});
