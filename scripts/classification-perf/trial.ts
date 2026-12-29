import assert from 'node:assert/strict';
import { readFileSync, statSync } from 'node:fs';
import type { Browser, Page } from '@playwright/test';
import { unzipSync } from 'fflate';
import { recipe, sha } from './fixtures.ts';
import { observe } from './observe.ts';
import { checkRestored, checkZip, committed, importImages, ready, storage, type Dataset } from './project.ts';
import { emptyPeak, monitor, type Peak } from './resources.ts';
import { serve, traffic, type buildSite } from './static.ts';
import { frameGaps, phases } from './timing.ts';

type Site = Awaited<ReturnType<typeof buildSite>>;
type Pass = 'first' | 'repeat' | 'retry';
export function trialRecord(count: number, attempt: number) {
  return {
    count, attempt, phase: 'launch', ms: {} as Record<string, number>,
    peak: emptyPeak(), perPhase: {} as Record<string, Peak>,
    usage: {} as Record<string, Awaited<ReturnType<typeof storage>>>,
    network: traffic(), modelTransfers: {} as Record<string, number>,
    projectBytes: 0, modelSha256: '', cancelStep: 0,
  };
}
export type Trial = ReturnType<typeof trialRecord>;

async function download(page: Page, name: string, expected: string) {
  const button = page.getByRole('button', { name });
  const file = page.waitForEvent('download');
  const start = performance.now();
  await button.click();
  const result = await file;
  assert.equal(result.suggestedFilename(), expected);
  const path = await result.path();
  assert(path);
  return { path, elapsed: performance.now() - start };
}

async function train(page: Page, data: Dataset, trial: Trial, pass: Pass | 'cancel', site: Site) {
  const ms = trial.ms;
  const before = trial.network.serverGets[site.modelUrl] ?? 0;
  const start = page.getByRole('button', { name: '学習してONNXを作成' });
  const result = page.locator('.download-button');
  if (pass === 'cancel') assert(await result.isVisible(), 'Expected an existing model before cancellation');
  await start.click();
  if (pass === 'cancel') {
    await page.waitForFunction(() => (window.__perf.job?.steps ?? 0) >= 2 || window.__perf.job?.error);
    assert.equal(await result.count(), 0);
    await page.getByRole('button', { name: '中断', exact: true }).click();
  }
  await page.waitForFunction(() => window.__perf.job?.end || window.__perf.job?.error);
  const job = await page.evaluate(() => window.__perf.job!);
  if (job.error) throw new Error(job.error);
  assert(job.end && job.end > job.start);
  trial.modelTransfers[pass] = (trial.network.serverGets[site.modelUrl] ?? 0) - before;
  if (pass === 'cancel') {
    assert(job.cancel && job.cancelledAtStep && job.cancelledAtStep < recipe.epochs && !job.result);
    ms.cancel = job.end - job.cancel;
    trial.cancelStep = job.cancelledAtStep;
    // Exercise the UI after the terminated worker's remaining SGD turns.
    await page.waitForTimeout(250);
    assert(await start.isEnabled());
    assert.equal(await result.count(), 0);
    assert(await page.evaluate(() => !window.__perf.stale && !window.__perf.job?.result));
    return;
  }
  assert(job.result && job.steps === recipe.epochs);
  const { summary, marks } = job.result;
  assert(summary.backend === 'wasm' && summary.epochs === recipe.epochs && summary.weightDeltaL2 > 0);
  assert(summary.trainingCount === data.train && summary.testCount === data.test);
  assert.equal(summary.predictions.length, data.test);
  if (pass === 'first') trial.modelSha256 = summary.modelSha256;
  assert.equal(summary.modelSha256, trial.modelSha256, 'Rerun changed the resulting ONNX');
  const gaps = frameGaps([...job.frames.filter(t => t < job.end!), job.end]);
  ms[pass] = job.end - job.start;
  ms[pass + '.frameP95'] = gaps.p95;
  ms[pass + '.frameMax'] = gaps.max;
  for (const [name, value] of Object.entries(phases(marks))) ms[pass + '.' + name] = value;
  assert(await result.isVisible());
  if (pass === 'retry') {
    const kit = await download(page, 'モデル一式をダウンロード', 'open-vision-model.zip');
    const files = unzipSync(readFileSync(kit.path));
    const report = JSON.parse(new TextDecoder().decode(files['report.json']));
    assert(report.verification.native.passed && report.verification.export.passed);
    assert.equal(report.verification.export.images, data.test + 1);
    assert(report.environment.threads === 1 && report.environment.crossOriginIsolated === false);
    assert.equal(sha(files['model.onnx']), trial.modelSha256);
    assert.deepEqual(JSON.parse(new TextDecoder().decode(files['labels.json'])), recipe.labels);
  }
}

export async function runTrial(browser: Browser, site: Site, data: Dataset, images: string, autosave: boolean,
  trial: Trial, save: () => void, stop: (reason: string) => void) {
  const server = await serve(site, trial.network, stop);
  const ms = trial.ms;
  let endMonitor = () => {};
  function phase(name: string) {
    trial.phase = name;
    save();
  }
  async function open(countDownloads: (name: string) => void) {
    const context = await browser.newContext({ serviceWorkers: 'block', acceptDownloads: true });
    server.attach(context);
    await context.addInitScript(observe);
    const page = await context.newPage();
    page.on('download', file => countDownloads(file.suggestedFilename()));
    endMonitor = await monitor(browser, page, trial.peak, trial.perPhase, () => trial.phase, stop);
    await page.goto(server.url);
    await ready(page, 0);
    assert.equal(await page.locator('.local-storage-status').count(), autosave ? 1 : 0);
    return page;
  }
  try {
    phase('open');
    const downloads: string[] = [];
    const page = await open(name => downloads.push(name));
    trial.usage.before = await storage(page);
    phase('import');
    ms.import = await importImages(page, images, data, autosave);
    let savedIds: string[] | undefined;
    if (autosave) {
      phase('save');
      const initial = await committed(page, data);
      ms.save = initial.save;
      ms.put = initial.put;
      trial.usage.first = await storage(page);
      phase('edit');
      await page.getByLabel('クラス1の名前').fill(recipe.labels[0]);
      const edit = await committed(page, data, initial.revision);
      assert.deepEqual(edit.ids, initial.ids);
      savedIds = edit.ids;
      ms.edit = edit.save;
      ms.editPut = edit.put;
      trial.usage.edit = await storage(page);
    }
    phase('backup');
    const backup = await download(page, 'プロジェクトをバックアップ', 'open-vision-project.zip');
    ms.backup = backup.elapsed;
    trial.projectBytes = statSync(backup.path).size;
    const ids = checkZip(backup.path, data);
    if (savedIds) assert.deepEqual(ids, savedIds);

    for (const pass of ['first', 'repeat', 'cancel'] as const) {
      phase(pass);
      await train(page, data, trial, pass, site);
    }
    assert.deepEqual(downloads, ['open-vision-project.zip']);
    phase('reload');
    const reload = performance.now();
    await page.reload();
    await ready(page, autosave ? data.count : 0);
    ms.reload = performance.now() - reload;
    trial.usage.reload = await storage(page);
    if (autosave) {
      await checkRestored(page, data);
      phase('retry');
      await train(page, data, trial, 'retry', site);
    }
    endMonitor();
    await page.close(); // keep context alive for the downloaded ZIP

    phase('openZip');
    const fresh = await open(name => downloads.push(name));
    phase('restore');
    fresh.once('dialog', dialog => dialog.accept());
    const restore = performance.now();
    await fresh.getByLabel('プロジェクトZIPを選択').setInputFiles(backup.path);
    await ready(fresh, data.count);
    ms.restore = performance.now() - restore;
    await checkRestored(fresh, data);
    if (!autosave) {
      phase('retry');
      await train(fresh, data, trial, 'retry', site);
    }
    assert.deepEqual(downloads, ['open-vision-project.zip', 'open-vision-model.zip']);
    assert.equal(trial.modelTransfers.first, 1);
    assert.equal(trial.network.unexpected, 0);
    phase('complete');
  } finally {
    endMonitor();
    server.close();
  }
}
