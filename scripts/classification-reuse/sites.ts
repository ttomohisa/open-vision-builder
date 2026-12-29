import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { build } from 'vite';
import { sha } from '../classification-perf/fixtures.ts';
import { buildSite } from '../classification-perf/static.ts';
import { timingPlugin } from '../classification-perf/timing.ts';
import { instrument } from './instrument.ts';

export type Site = Awaited<ReturnType<typeof buildSite>>;

export async function sites(out: string) {
  const A = await buildSite(join(out, 'A'));
  const preprocessing = sha(readFileSync('src/ml/preprocess.ts'));
  const base = process.env.OVB_BASE ?? '/open-vision-builder/';
  const outDir = join(out, 'B');
  // Share the allowlisted public bytes. Vite hashes the Worker URL into the
  // App, so serve the complete matching set of B assets, not a URL rewrite.
  await build({
    logLevel: 'error', base, build: { outDir, copyPublicDir: false },
    worker: { plugins: () => [{
      name: 'experimental-frozen-features', enforce: 'pre',
      transform(source, id) {
        if (id.endsWith('/src/worker.ts')) return instrument(source, preprocessing);
      },
    }, timingPlugin()] },
  });
  const files = new Map([...A.files].filter(([path]) => !path.startsWith(base + 'assets/')));
  files.set(base, readFileSync(join(outDir, 'index.html')));
  const assets = readdirSync(join(outDir, 'assets'));
  for (const name of assets) files.set(base + 'assets/' + name, readFileSync(join(outDir, 'assets', name)));
  const workers = assets.filter(name => /^worker-.*\.js$/.test(name));
  assert.equal(workers.length, 1);
  const worker = files.get(base + 'assets/' + workers[0])!;
  assert(worker.includes('stepStart') && worker.includes(preprocessing));
  assert(![...A.files].some(([path, bytes]) => path.endsWith('.js') && bytes.includes(preprocessing)));
  return { A, B: { ...A, files, workerSha: sha(worker) }, preprocessing };
}
