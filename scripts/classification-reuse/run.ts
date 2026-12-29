// Explicit opt-in via run.sh. No data, models or timings from previous runs
// are used as a substitute for an A or B observation.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { chromium, type Browser } from '@playwright/test';
import { counts, fixture, recipe, sha } from '../classification-perf/fixtures.ts';
import { observe } from '../classification-perf/observe.ts';
import { prepareImages, ready } from '../classification-perf/project.ts';
import { emptyPeak, environment, limits, monitor, remainingMemory, stopReason } from '../classification-perf/resources.ts';
import { serve, traffic } from '../classification-perf/static.ts';
import { comparePairs, criteria, order, type Case, type Mode, type Timing } from './comparison.ts';
import { connectTab } from './instrument.ts';
import { lifecycle, measure, preflight } from './session.ts';
import { sites } from './sites.ts';
import type { Evidence } from './verify.ts';

const [helpers, command, ...extra] = process.argv.slice(2);
assert((command === '--check' || command === '--run') && !extra.length, 'Use run.sh --check or --run');
const checking = command === '--check';
const baseline = JSON.parse(readFileSync(new URL(
  '../../docs/verification/evidence/2026-12-29-classification-browser-ef23147.json', import.meta.url), 'utf8'));
const git = (...args: string[]) => execFileSync('git', args, { encoding: 'utf8' }).trim();
const app = ['src', 'public', 'package.json', 'package-lock.json', 'vite.config.ts', 'index.html', 'scripts/predict.py'];
git('diff', '--exit-code', baseline.appSha, '--', ...app);
assert(!git('status', '--porcelain', '--', ...app, ...(checking ? [] : ['scripts/classification-reuse'])),
  'Use clean app and measurement sources');
assert(existsSync('.venv/bin/python'));
const out = mkdtempSync(resolve('artifacts/classification-reuse', checking ? 'check-' : 'run-'));
console.log('Output:', out);
const images = join(out, 'images');
type Item = { count: number; pair: number; mode: Mode; kind: 'preflight' | 'measure' | 'lifecycle' };
type RecordItem = Item & {
  phase: string; first?: Timing; repeat?: Timing; peak: ReturnType<typeof emptyPeak>;
  network: ReturnType<typeof traffic>; control?: Awaited<ReturnType<typeof lifecycle>>;
};
function schedule() {
  const items: Item[] = [];
  for (const count of counts) {
    if (!checking) order.forEach((modes, i) => {
      for (const mode of modes) items.push({ count, pair: i + 1, mode: mode as Mode, kind: 'measure' });
    });
    if (count === 12) for (const mode of ['A', 'B'] as const) {
      items.push({ count, pair: 0, mode, kind: checking ? 'preflight' : 'lifecycle' });
    }
  }
  return items;
}

const budget = { caseMs: limits.caseMs, totalMs: 25 * 60_000, stopRss: limits.stopRss,
  reserve: limits.reserve, sampleMs: limits.sampleMs };
const records: RecordItem[] = [], proofs: Evidence = {};
const state = { status: 'preparing', reason: '', records, proofs };
const cases: Case[] = [];
let browser: Browser | undefined;
function save() {
  writeFileSync(join(out, 'run.tmp'), JSON.stringify(state, null, 2));
  renameSync(join(out, 'run.tmp'), join(out, 'run.json'));
}
function stop(reason: string) {
  if (state.reason) return;
  state.status = 'stopped';
  state.reason = reason;
  save();
  void browser?.close().catch(() => {});
}
function active() {
  if (state.reason) throw new Error(state.reason);
  const reason = stopReason(null, remainingMemory());
  if (reason) throw new Error(reason);
}

async function run() {
  save();
  active();
  const builds = await sites(out);
  active();
  const inputs = prepareImages(images);
  const replacement = fixture(64);
  assert.equal(sha(replacement.bytes), 'be887d188ccb3011425b9d1630ae16866aeb49c3b352f710265705d01eb96b3c');
  for (const [i, data] of inputs.entries()) {
    assert.equal(data.sha256, baseline.results[i].sha256);
    assert(!data.items.some(item => item.inputSha256 === replacement.inputSha256));
  }
  assert.equal(builds.A.manifest.artifact.sha256, baseline.onnx.sha256);
  assert.equal(builds.A.workerSha, baseline.workerSha256);
  browser = await chromium.launch();
  active();
  const info = {
    schema: 1, appSha: baseline.appSha, checkout: git('rev-parse', 'HEAD'), helpers,
    workerSha256: { A: builds.A.workerSha, B: builds.B.workerSha }, preprocessing: builds.preprocessing,
    source: builds.A.manifest.source, onnx: builds.A.manifest.artifact, png: baseline.png, recipe,
    backend: 'WASM', threads: 1, environment: { ...environment, chromium: browser.version(),
      playwright: JSON.parse(readFileSync('node_modules/@playwright/test/package.json', 'utf8')).version },
    started: new Date().toISOString(), budget, criteria, order,
  };
  await browser.close();
  active();
  const items = schedule();
  writeFileSync(join(out, 'plan.json'), JSON.stringify({ ...info, inputs,
    replacement: { sha256: sha(replacement.bytes), inputSha256: replacement.inputSha256, bytes: replacement.bytes.length },
    items }, null, 2), { flag: 'wx' });

  state.status = 'running';
  const deadline = performance.now() + budget.totalMs;
  for (const item of items) {
    active();
    const remaining = Math.min(budget.caseMs, deadline - performance.now());
    assert(remaining > 0, 'Total time limit');
    const timer = setTimeout(() => stop('Time limit'), remaining);
    const row: RecordItem = { ...item, phase: 'launch', peak: emptyPeak(), network: traffic() };
    records.push(row);
    save();
    const phase = (value: string) => { active(); row.phase = value; save(); };
    const { count, pair, mode, kind } = item;
    const data = inputs.find(d => d.count === count)!;
    let close = () => {}, endMonitor = () => {};
    try {
      browser = await chromium.launch({ timeout: Math.ceil(remaining) });
      active();
      assert.equal(browser.version(), info.environment.chromium);
      const server = await serve(builds[mode], row.network, stop);
      close = server.close;
      const context = await browser.newContext({ serviceWorkers: 'block', acceptDownloads: true });
      server.attach(context);
      await context.addInitScript(observe);
      if (mode === 'B') await context.addInitScript(connectTab);
      const page = await context.newPage();
      const downloads: string[] = [];
      page.on('download', d => downloads.push(d.suggestedFilename()));
      endMonitor = await monitor(browser, page, row.peak, {}, () => row.phase, stop);
      await page.goto(server.url);
      await ready(page, 0);
      const session = { page, data, mode, out, images, replacement: replacement.bytes, proofs, phase };
      if (kind === 'preflight') await preflight(session);
      else if (kind === 'lifecycle') row.control = await lifecycle(session);
      else {
        const times = await measure(session, row);
        cases.push({ count, pair, mode, ...times, peak: row.peak });
      }
      assert.deepEqual(downloads, checking ? [] : ['open-vision-model.zip']);
      assert.equal(row.network.unexpected, 0);
      assert.equal(row.network.serverGets[builds[mode].modelUrl] ?? 0, checking ? 0 : kind === 'measure' ? 2 : 5);
      phase('complete');
      console.log(count, pair, mode, kind, row.first && row.repeat ? [row.first.total, row.repeat.total] : row.control ?? '');
    } finally {
      endMonitor();
      close();
      await browser?.close();
      clearTimeout(timer);
      save();
    }
  }
  active();
  if (checking) {
    state.status = 'checked';
    console.log('Both builds loaded; no training.', info.workerSha256);
    return;
  }
  const results = counts.map(count => comparePairs(count, cases.filter(row => row.count === count)));
  const controls = records.filter(row => row.control).map(row => ({ mode: row.mode, ...row.control! }));
  assert.equal(controls.length, 2);
  for (const key of ['12', '32', '64', 'changed']) {
    const proof = proofs[key];
    assert(proof.cpu && proof.downloads === (key === 'changed' ? 2 : 8));
    assert.equal(proof.jobs, key === 'changed' ? 4 : key === '12' ? 18 : 16);
  }
  const requests = (side: 'browserGets' | 'serverGets') => records.reduce((n, r) =>
    n + Object.values(r.network[side]).reduce((a, b) => a + b, 0), 0);
  const network = { origins: records.map(r => r.network.origin),
    browserGets: requests('browserGets'), serverGets: requests('serverGets'),
    unexpected: records.reduce((n, r) => n + r.network.unexpected, 0) };
  assert.equal(network.unexpected, 0);
  const outside = results.flatMap(r => r.outside.map(key => r.count + '.' + key));
  for (const c of controls) if (c.interruption.ms > criteria.cancelMs) outside.push(c.mode + '.cancel');
  const summary = { ...info, finished: new Date().toISOString(), results, controls, proofs, network, outside };
  writeFileSync(join(out, 'summary.json'), JSON.stringify(summary, null, 2) + '\n', { flag: 'wx' });
  state.status = 'complete';
  console.log('Outside criteria:', outside);
}

process.once('SIGINT', () => stop('SIGINT'));
process.once('SIGTERM', () => stop('SIGTERM'));
try {
  await run();
} catch (error) {
  stop(error instanceof Error ? error.message : 'Measurement error');
  console.error(error);
  process.exitCode = 1;
} finally {
  save();
  await browser?.close();
}
