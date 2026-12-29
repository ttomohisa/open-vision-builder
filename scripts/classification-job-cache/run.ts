import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { chromium, type Browser } from '@playwright/test';
import { recipe, seed, sha } from '../classification-perf/fixtures.ts';
import { prepareImages, ready } from '../classification-perf/project.ts';
import { emptyPeak, environment, limits, monitor, remainingMemory, stopReason, type Peak } from '../classification-perf/resources.ts';
import { serve, traffic } from '../classification-perf/static.ts';
import { comparePairs, criteria, order, type Mode } from '../classification-reuse/comparison.ts';
import type { Evidence } from '../classification-reuse/verify.ts';
import { effects, guard, range } from './decision.ts';
import { cancel, safety, train, verify, type Job } from './jobs.ts';
import { alternateModel, buildPair, observeContext } from './probe.ts';
import { persist, prepare, type Measurements } from './storage.ts';

const [out, A, B, perf, reuse, command, ...extra] = process.argv.slice(2);
assert(['--check', '--safety', '--run'].includes(command) && !extra.length, 'Use --check, --safety or --run');
const checking = command === '--check', functional = command === '--safety', comparing = command === '--run';
const git = (...args: string[]) => execFileSync('git', args, { encoding: 'utf8' }).trim();
const tools = 'scripts/classification-job-cache';
if (!checking) assert(!git('status', '--porcelain', '--', tools), 'Commit the measurement source first');
const work = resolve('artifacts/classification-job-cache');
const images = join(out, 'images');
const budget = { totalMs: (comparing ? 25 : 8) * 60_000, caseMs: functional ? 480_000 : limits.caseMs,
  stopRss: limits.stopRss, reserve: limits.reserve, sampleMs: limits.sampleMs };
const items: { count: number; pair: number; mode: Mode }[] = [];
if (comparing) {
  for (const count of [32, 64]) order.forEach((modes, pair) => {
    for (const mode of modes) items.push({ count, pair: pair + 1, mode: mode as Mode });
  });
} else for (const mode of ['A', 'B'] as const) items.push({ count: 12, pair: 0, mode });

function row(item: typeof items[number]) {
  return { ...item, phase: 'launch', network: traffic(), peak: emptyPeak(), perPhase: {} as Record<string, Peak>,
    jobs: {} as Record<string, Job>, ms: {} as Measurements,
    saved: undefined as Awaited<ReturnType<typeof persist>> | undefined,
    safety: undefined as Awaited<ReturnType<typeof safety>> | undefined };
}
type Row = ReturnType<typeof row>;
const records: Row[] = [], proofs: Evidence = {};
const state = { status: 'preparing', reason: '', records, proofs };
let browser: Browser | undefined;
function write(file: string, data: unknown) {
  writeFileSync(file + '.tmp', JSON.stringify(data, null, 2) + '\n');
  renameSync(file + '.tmp', file);
}
const save = () => write(join(out, 'run.json'), state);
function stop(reason: string) {
  if (state.reason) return;
  state.status = 'stopped';
  state.reason = reason;
  save();
  void browser?.close().catch(() => {});
}
function active() {
  const reason = state.reason || stopReason(null, remainingMemory());
  if (reason) throw Error(reason);
}

function compare(count: number) {
  const rows = records.filter(r => r.count === count);
  const by = (mode: Mode) => rows.filter(r => r.mode === mode);
  const timing = comparePairs(count, rows.map(r => ({ ...r, first: r.jobs.first, repeat: r.jobs.repeat })));
  const extra = effects(by('A'), by('B'));
  function details(group: Row[]) {
    const passes = ['first', 'repeat'].map(name => {
      const jobs = group.map(r => r.jobs[name]);
      const worker = Object.fromEntries(['init', 'features', 'train', 'onnx', 'verify', 'evaluate', 'report', 'kit']
        .map(phase => [phase, range(jobs.map(j => j.worker[phase]))[1]]));
      return [name, { worker, frozen: jobs.map(j => j.frozen), evaluation: jobs.map(j => j.evaluation),
        totals: jobs.map(j => j.total), extraction: jobs.map(j => j.worker.features),
        rss: group.map(r => r.perPhase[name].rss), pageHeap: group.map(r => r.perPhase[name].pageHeap) }];
    });
    return { ...Object.fromEntries(passes), usageEstimate: group.map(r => r.saved!.estimate.usage),
      projectBytes: group.map(r => r.saved!.projectBytes), import: range(group.map(r => r.ms.import)),
      put: range(group.map(r => r.ms.put)), editPut: range(group.map(r => r.ms.editPut)) };
  }
  return { ...timing, ...extra, detail: { A: details(by('A')), B: details(by('B')) },
    outside: [...timing.outside, ...extra.outside] };
}

async function run() {
  console.log('Output:', out);
  save();
  active();
  const builds = await buildPair(out);
  const datasets = prepareImages(images);
  assert.deepEqual(datasets.map(d => d.sha256), [
    'e45a0f8ab20e163fc2af15243e61f44db6a6a56f4fadab9374c7300ca46841cb',
    'bcb1a765b6ebccc345ca516259e8de7e2f4aad230a71bfa39caab21ce3825647',
    '9a59a29ed66a5c7af2379d2d20649b9dfc5b7e2d564fdb8cacb30d8557efc7ee',
  ]);
  active();
  browser = await chromium.launch();
  const versions = { ...environment, chromium: browser.version(),
    playwright: JSON.parse(readFileSync('node_modules/@playwright/test/package.json', 'utf8')).version };
  await browser.close();
  const sources = { A, B, perf, reuse, tools: checking ? 'preflight' : git('rev-parse', 'HEAD:' + tools),
    workers: { A: builds.A.workerSha, B: builds.B.workerSha }, preprocessing: sha(readFileSync(join(out, 'src/ml/preprocess.ts'))),
    onnx: builds.A.manifest.artifact.sha256, versions };
  const proofPath = join(work, 'safety.json');
  if (comparing) {
    assert(existsSync(proofPath), 'First run --safety');
    const previous = JSON.parse(readFileSync(proofPath, 'utf8'));
    assert.equal(previous.status, 'safe');
    assert.deepEqual(previous.sources, sources, 'Repeat functional checks after code/environment changes');
  }
  const info = { schema: 1, command, sources, checkout: git('rev-parse', 'HEAD'), started: new Date().toISOString(),
    seed, inputs: datasets.map(({ items, ...input }) => input), recipe, backend: 'WASM', threads: 1, budget, criteria, guard, order };
  write(join(out, 'plan.json'), { ...info, datasets, items, manifest: builds.A.manifest });
  state.status = 'running';
  const end = performance.now() + budget.totalMs;
  for (const item of items) {
    active();
    const record = row(item);
    const { count, pair, mode } = item;
    const data = datasets.find(d => d.count === count)!, site = builds[mode];
    records.push(record);
    save();
    const phase = (name: string) => { active(); record.phase = name; save(); };
    const remaining = Math.min(budget.caseMs, end - performance.now());
    assert(remaining > 0, 'Time limit');
    const timer = setTimeout(() => stop('Time limit'), remaining);
    let close = () => {}, unwatch = () => {};
    try {
      browser = await chromium.launch({ timeout: Math.ceil(remaining) });
      assert.equal(browser.version(), versions.chromium);
      const server = await serve(site, record.network, stop);
      close = server.close;
      const open = async () => {
        const context = await browser!.newContext({ serviceWorkers: 'block', acceptDownloads: true });
        server.attach(context);
        await observeContext(context, functional);
        const page = await context.newPage();
        page.setDefaultTimeout(90_000);
        unwatch = await monitor(browser!, page, record.peak, record.perPhase, () => record.phase, stop);
        await page.goto(server.url);
        await ready(page, 0);
        return page;
      };
      phase('open');
      const page = await open();
      const saved = await prepare(page, data, images, record.ms, phase);
      const session = { page, data, mode, hash: sources.onnx, ids: saved.ids, phase, jobs: record.jobs, proofs, out };
      if (functional) {
        record.safety = await safety(session, alternateModel(site, out));
      } else {
        if (comparing) {
          await train(session, 'first', count);
          await train(session, 'repeat', 0);
          await verify(session);
          const interruption = await cancel(session, count);
          record.ms.cancel = interruption.ms;
          record.ms.step = interruption.step;
        }
        record.saved = await persist(page, data, saved, record.ms, phase, async () => {
          unwatch();
          await page.close();
          return open();
        });
      }
      assert.equal(record.network.unexpected, 0);
      if (checking) {
        assert.equal(record.network.serverGets[site.modelUrl] ?? 0, 0);
        assert.equal(Object.keys(record.jobs).length, 0);
      }
      phase('complete');
      console.log(count, pair, mode, 'complete', Object.values(record.jobs).map(j => [j.frozen, Math.round(j.total)]));
    } finally {
      unwatch();
      close();
      await browser?.close();
      clearTimeout(timer);
      save();
    }
  }
  active();
  const total = (side: 'browserGets' | 'serverGets') => records.reduce((n, r) =>
    n + Object.values(r.network[side]).reduce((a, b) => a + b, 0), 0);
  const network = { origins: [...new Set(records.map(r => new URL(r.network.origin).hostname))],
    browserGets: total('browserGets'), serverGets: total('serverGets'),
    unexpected: records.reduce((n, r) => n + r.network.unexpected, 0) };
  assert.equal(network.unexpected, 0);
  const results = comparing ? [32, 64].map(compare) : [];
  if (comparing) for (const key of ['32', '64']) {
    const proof = proofs[key];
    assert(proof.cpu && proof.jobs === 16 && proof.downloads === 8);
  }
  const controls = records.filter(r => r.safety).map(r => ({ mode: r.mode, ...r.safety,
    calls: Object.fromEntries(Object.entries(r.jobs).map(([k, v]) => [k, [v.frozen, v.evaluation, v.sent, v.received]])) }));
  const outside = results.flatMap(r => r.outside.map(k => r.count + '.' + k));
  state.status = checking ? 'checked' : functional ? 'safe' : 'complete';
  const summary = { ...info, status: state.status, finished: new Date().toISOString(), results, controls, proofs, network, outside };
  write(join(out, 'summary.json'), summary);
  if (functional) write(proofPath, summary);
  console.log(state.status, outside);
}

process.once('SIGINT', () => stop('SIGINT'));
process.once('SIGTERM', () => stop('SIGTERM'));
try { await run(); }
catch (error) {
  stop(error instanceof Error ? error.message : 'Unknown failure');
  console.error(error);
  process.exitCode = 1;
} finally {
  save();
  await browser?.close();
}
