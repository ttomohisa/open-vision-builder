import assert from 'node:assert/strict';
import type { Page } from '@playwright/test';
import { recipe, sha } from '../classification-perf/fixtures.ts';
import { checkRestored, committed, importImages, ready, type Dataset } from '../classification-perf/project.ts';
import { frameGaps, phases } from '../classification-perf/timing.ts';
import type { Mode, Timing } from './comparison.ts';
import { checkKit, checkOutput, type Evidence } from './verify.ts';

type Session = {
  page: Page; mode: Mode; data: Dataset; images: string; replacement: Buffer; proofs: Evidence;
  out: string; phase: (value: string) => void;
};
type Inputs = { data: Dataset; revision: number; evaluationIds: string[] };

function inputs(data: Dataset, saved: { revision: number; ids: string[] }): Inputs {
  return { data, revision: saved.revision, evaluationIds: saved.ids.filter((_, i) => data.items[i].split === 'test') };
}

export async function prepare(s: Session) {
  const { page, data } = s;
  s.phase('import');
  await importImages(page, s.images, data, true);
  const initial = await committed(page, data);
  await page.getByLabel('クラス1の名前').fill(recipe.labels[0]);
  return inputs(data, await committed(page, data, initial.revision));
}

async function change(s: Session, before: Inputs) {
  s.phase('replace');
  const { page, data, replacement } = s;
  const [first, ...rest] = data.items;
  await page.getByRole('button', { name: first.name + 'を削除', exact: true }).click();
  await ready(page, data.count - 1);
  await page.getByLabel('クラス1の学習用画像を追加').setInputFiles({
    name: first.name, mimeType: 'image/png', buffer: replacement,
  });
  await ready(page, data.count);
  const changed = { ...data, items: [...rest, { ...first, sha256: sha(replacement), size: replacement.length }] };
  const after = inputs(changed, await committed(page, changed, before.revision));
  assert.deepEqual(after.evaluationIds, before.evaluationIds);
  return after;
}

async function reload(s: Session, changed: Inputs) {
  s.phase('reload');
  await s.page.reload();
  await ready(s.page, s.data.count);
  // Storage preserves insertion order. The UI groups train/test by class.
  const groups = (i: Dataset['items'][number]) => i.label * 2 + Number(i.split === 'test');
  const items = [...changed.data.items].sort((a, b) => groups(a) - groups(b));
  await checkRestored(s.page, { ...changed.data, items });
  assert.equal(await s.page.evaluate(() => window.__reuse), undefined);
}

// Also exercise import, commit and same-name replacement before the timed run.
// Never press the Train button in --check.
export async function preflight(s: Session) {
  await reload(s, await change(s, await prepare(s)));
}

const start = (page: Page) => page.getByRole('button', { name: '学習してONNXを作成' });

async function train(s: Session, input: Inputs, phase: 'first' | 'repeat' | 'changed' | 'restored'): Promise<Timing> {
  s.phase(phase);
  const { page, mode, proofs } = s;
  const { data } = input;
  const edited = phase === 'changed' || phase === 'restored';
  const prior = await page.evaluate(() => window.__reuse?.publications ?? 0);
  await start(page).click();
  await page.waitForFunction(() => window.__perf.job?.end || window.__perf.job?.error);
  const { job, stale, stats } = await page.evaluate(() => ({
    job: window.__perf.job!, stale: window.__perf.stale, stats: window.__reuse,
  }));
  if (job.error) throw new Error(job.error);
  assert(!stale && job.result && job.end && job.end > job.start && job.steps === recipe.epochs);
  assert(await page.locator('.download-button').isVisible());
  if (mode === 'B') {
    const hits = phase === 'repeat' ? data.count : phase === 'changed' ? data.count - 1 : 0;
    assert.deepEqual(stats, { publications: prior + 1, entries: data.count, hits, bytes: data.count * 1280 * 4 });
  } else assert.equal(stats, undefined);
  const { summary, marks } = job.result;
  assert.deepEqual(summary.predictions.map(p => p.id), input.evaluationIds);
  const key = edited ? 'changed' : String(data.count);
  const proof = checkOutput(proofs, key, data, summary);
  if (edited) assert.notEqual(proof.modelSha256, proofs['12'].modelSha256);
  const gaps = frameGaps([...job.frames.filter(t => t < job.end!), job.end]);
  return { total: job.end - job.start, worker: phases(marks), hits: stats?.hits ?? 0,
    vectorBytes: stats?.bytes ?? 0, frameP95: gaps.p95, frameMax: gaps.max };
}

export async function measure(s: Session, record: { first?: Timing; repeat?: Timing }) {
  const original = await prepare(s);
  record.first = await train(s, original, 'first');
  record.repeat = await train(s, original, 'repeat');
  s.phase('verify');
  await checkKit(s.page, s.out, s.proofs[String(s.data.count)], s.data);
  return { first: record.first, repeat: record.repeat };
}

async function cancel(s: Session) {
  s.phase('cancel');
  const { page } = s;
  const before = await page.evaluate(() => window.__reuse);
  await start(page).click();
  // Observe actual progress and cancel within the SGD loop, not a fixed delay.
  await page.waitForFunction(() => {
    const job = window.__perf.job!;
    if (job.error || job.end) throw new Error(job.error || 'Missed cancellation');
    if (job.steps < 2) return false;
    if (document.querySelector('.download-button')) throw new Error('Stale download during training');
    document.querySelector<HTMLButtonElement>('.button-cancel')!.click();
    return true;
  });
  await page.waitForFunction(() => window.__perf.job?.end);
  await page.waitForTimeout(250);
  assert(await start(page).isEnabled());
  assert.equal(await page.locator('.download-button').count(), 0);
  const { job, stale, stats } = await page.evaluate(() => ({
    job: window.__perf.job!, stale: window.__perf.stale, stats: window.__reuse,
  }));
  assert(job.cancel && job.end && job.cancelledAtStep && job.cancelledAtStep < recipe.epochs);
  assert(!job.result && !job.error && !stale);
  assert.deepEqual(stats, before);
  return { step: job.cancelledAtStep, ms: job.end - job.cancel };
}

export async function lifecycle(s: Session) {
  const { page } = s;
  const original = await prepare(s);
  await train(s, original, 'first');
  const changed = await change(s, original);
  const interruption = await cancel(s);
  const retry = await train(s, changed, 'changed');
  s.phase('verify');
  await checkKit(page, s.out, s.proofs.changed, changed.data);
  await reload(s, changed);
  const restored = await train(s, changed, 'restored');
  s.phase('duplicate');
  const prior = await page.evaluate(() => window.__reuse);
  await page.getByLabel('クラス1の評価用画像を追加').setInputFiles({
    name: 'same-pixels.png', mimeType: 'image/png', buffer: s.replacement,
  });
  await ready(page, s.data.count + 1);
  await start(page).click();
  await page.getByRole('alert').filter({ hasText: '同一の画像が重複' }).waitFor();
  assert.equal(await page.locator('.download-button').count(), 0);
  assert.deepEqual(await page.evaluate(() => window.__reuse), prior);
  assert(await page.evaluate(() => !window.__perf.stale && !window.__perf.job?.result));
  return { interruption, changedHits: retry.hits, reloadHits: restored.hits, duplicateRejected: true };
}
