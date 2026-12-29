// Explicit opt-in only. Run from the respective checkout after npm run build.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { chromium, type Browser } from '@playwright/test';
import { height, recipe, seed, sha, width } from './fixtures.ts';
import { prepareImages, ready } from './project.ts';
import { environment, limits, remainingMemory, stopReason } from './resources.ts';
import { buildSite, serve, traffic } from './static.ts';
import { networkSummary, summarize } from './summary.ts';
import { runTrial, trialRecord, type Trial } from './trial.ts';

const { values: args } = parseArgs({ options: {
  run: { type: 'boolean' }, check: { type: 'boolean' }, 'app-ref': { type: 'string', default: 'HEAD' },
} });
assert(Boolean(args.run) !== Boolean(args.check), 'Specify --check (no training) or --run');
const git = (...params: string[]) => execFileSync('git', params, { encoding: 'utf8' }).trim();
const appSha = git('rev-parse', '--verify', '--end-of-options', args['app-ref'] + '^{commit}');
const appFiles = ['src', 'public', 'index.html', 'vite.config.ts', 'package.json', 'package-lock.json'];
git('diff', '--exit-code', appSha, '--', ...appFiles);
assert(!git('status', '--porcelain', '--', ...appFiles), 'Expected clean app sources');
const harnessSha256 = sha(readdirSync(import.meta.dirname).filter(f => f.endsWith('.ts')).sort()
  .map(f => f + ':' + sha(readFileSync(join(import.meta.dirname, f)))).join('\n'));
const autosave = existsSync('src/local-draft.ts');
const base = resolve('artifacts/classification-perf');
mkdirSync(base, { recursive: true });
const out = mkdtempSync(join(base, args.run ? 'run-' : 'check-'));
console.log('Output:', out);
const images = join(out, 'images');
const trials: Trial[] = [];
const state = { status: 'preparing', reason: '', appSha, autosave, trials };
function save() {
  writeFileSync(join(out, 'run.tmp'), JSON.stringify(state, null, 2));
  renameSync(join(out, 'run.tmp'), join(out, 'run.json'));
}

let browser: Browser | undefined;
function stop(reason: string) {
  if (state.reason) return;
  state.status = 'stopped';
  state.reason = reason;
  save();
  void browser?.close().catch(() => {});
}

// A signal can arrive while setup or browser shutdown is still pending.
// Never replace a saved stop with "running" or append an unstarted attempt.
function checkActive() {
  if (state.reason) throw new Error(state.reason);
}

async function main() {
  save();
  assert(!stopReason(null, remainingMemory()), 'Insufficient free memory before preparation');
  const site = await buildSite(join(out, 'site'));
  checkActive();
  const inputs = prepareImages(images);
  browser = await chromium.launch();
  checkActive();
  const info = {
    schema: 1, appSha, checkout: git('rev-parse', 'HEAD'), harnessSha256, workerSha256: site.workerSha,
    autosave, environment: { ...environment, chromium: browser.version(),
      playwright: JSON.parse(readFileSync('node_modules/@playwright/test/package.json', 'utf8')).version },
    backend: 'WASM', ortThreads: 1, source: site.manifest.source, onnx: site.manifest.artifact,
    png: { width, height, seed }, recipe, limits, started: new Date().toISOString(),
  };
  writeFileSync(join(out, 'plan.json'), JSON.stringify({ ...info, inputs }, null, 2), { flag: 'wx' });
  if (args.check) {
    const log = traffic();
    const server = await serve(site, log, stop);
    try {
      const context = await browser.newContext({ serviceWorkers: 'block' });
      server.attach(context);
      const page = await context.newPage();
      await page.goto(server.url);
      await ready(page, 0);
      assert.equal(await page.locator('.local-storage-status').count(), autosave ? 1 : 0);
      assert(!log.unexpected && !state.reason);
      state.status = 'checked';
      console.log('App loaded, no training.', { appSha, autosave, harnessSha256 });
    } finally { server.close(); }
    return;
  }
  await browser.close();
  checkActive();
  state.status = 'running';
  const deadline = performance.now() + limits.suiteMs;
  const results = [];
  for (const data of inputs) {
    for (let attempt = 1; attempt <= limits.trials; attempt++) {
      checkActive();
      const budget = Math.min(limits.caseMs, deadline - performance.now());
      assert(budget > 0 && !stopReason(null, remainingMemory()), 'Time or memory budget exhausted');
      const trial = trialRecord(data.count, attempt);
      trials.push(trial);
      save();
      const timer = setTimeout(() => stop('Time budget exhausted'), budget);
      try {
        browser = await chromium.launch({ timeout: Math.ceil(budget) });
        checkActive();
        assert.equal(browser.version(), info.environment.chromium);
        await runTrial(browser, site, data, images, autosave, trial, save, stop);
        checkActive();
        console.log(data.count, attempt, trial.phase, Math.round(trial.ms.first), 'ms', trial.peak);
      } finally {
        clearTimeout(timer);
        await browser?.close();
      }
    }
    results.push(summarize(data, trials.slice(-limits.trials), autosave));
  }
  checkActive();
  const summary = { ...info, finished: new Date().toISOString(), results, network: networkSummary(trials) };
  writeFileSync(join(out, 'summary.json'), JSON.stringify(summary, (_, v) =>
    typeof v === 'number' && !Number.isInteger(v) ? +v.toFixed(2) : v) + '\n', { flag: 'wx' });
  state.status = 'complete';
}

process.once('SIGINT', () => stop('SIGINT'));
process.once('SIGTERM', () => stop('SIGTERM'));
try {
  await main();
} catch (error) {
  stop(error instanceof Error ? error.message : 'Runner failure');
  console.error(state.reason, error);
  process.exitCode = 1;
} finally {
  save();
  await browser?.close();
}
