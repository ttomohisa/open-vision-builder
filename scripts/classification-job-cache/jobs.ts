import assert from 'node:assert/strict';
import { crc32 } from 'node:zlib';
import type { Page } from '@playwright/test';
import { fixture, recipe, sha } from '../classification-perf/fixtures.ts';
import { checkRestored, committed, ready, type Dataset } from '../classification-perf/project.ts';
import { phases, frameGaps } from '../classification-perf/timing.ts';
import type { Mode, Timing } from '../classification-reuse/comparison.ts';
import { checkKit, checkOutput, type Evidence } from '../classification-reuse/verify.ts';
import type { alternateModel } from './probe.ts';

export type Job = Timing & { frozen: number; evaluation: number; sent: number; received: number };
export type Session = {
  page: Page; data: Dataset; ids: string[]; mode: Mode; hash: string; proofs: Evidence; out: string;
  phase: (name: string) => void; jobs: Record<string, Job>;
};
const start = (page: Page) => page.getByRole('button', { name: '学習してONNXを作成' });

export async function train(s: Session, name: string, misses: number, key = String(s.data.count)) {
  const { page, data, ids, mode } = s;
  s.phase(name);
  await start(page).click();
  await page.waitForFunction(() => window.__perf.job?.end || window.__perf.job?.error);
  const { job, stale, audit } = await page.evaluate(() => ({
    job: window.__perf.job!, stale: window.__perf.stale, audit: window.__audit!,
  }));
  if (job.error) throw Error(job.error);
  assert(!stale && job.result && job.end && job.end > job.start && job.steps === recipe.epochs);
  assert(await page.locator('.download-button').isVisible());
  const { summary, marks } = job.result;
  const frozen = mode === 'A' ? data.count : misses;
  assert(audit.terminated);
  assert.deepEqual(audit.calls, { model: s.hash, native: 1, frozen, reference: 1, evaluation: data.test,
    inputs: data.items.map(item => item.inputSha256) });
  const switched = name === 'switch' || name === 'original';
  const expectedSent = mode === 'A' ? 0 : switched ? data.count : data.count - misses;
  assert.equal(audit.sent, expectedSent);
  assert.equal(audit.received, mode === 'A' ? 0 : misses);
  assert.equal(audit.bytes, (audit.sent + audit.received) * 1280 * 4);
  if (audit.labels) {
    assert.deepEqual(audit.labels, name === 'settings' ? ['gold', 'blue'] : recipe.labels);
    assert.equal(audit.rate, name === 'settings' ? 0.02 : recipe.learningRate);
  }
  assert.deepEqual(summary.predictions.map(p => p.id), ids.filter((_, i) => data.items[i].split === 'test'));
  checkOutput(s.proofs, key, data, summary);
  const gaps = frameGaps([...job.frames.filter(t => t < job.end!), job.end]);
  s.jobs[name] = { total: job.end - job.start, worker: phases(marks), hits: data.count - frozen,
    frozen, evaluation: audit.calls.evaluation, sent: audit.sent, received: audit.received,
    vectorBytes: mode === 'A' ? 0 : data.count * 1280 * 4, frameP95: gaps.p95, frameMax: gaps.max };
}

export async function verify(s: Session, key = String(s.data.count)) {
  s.phase('verify');
  await checkKit(s.page, s.out, s.proofs[key], s.data);
}

export async function cancel(s: Session, expectedSent: number) {
  s.phase('cancel');
  const { page } = s;
  await start(page).click();
  await page.waitForFunction(() => {
    const job = window.__perf.job!;
    if (job.error || job.end) throw Error(job.error || 'Missed interruption');
    if (job.steps < 2) return false;
    if (document.querySelector('.download-button')) throw Error('Stale download');
    document.querySelector<HTMLButtonElement>('.button-cancel')!.click();
    return true;
  });
  await page.waitForFunction(() => window.__perf.job?.end);
  await page.waitForTimeout(250);
  const { job, stale, audit } = await page.evaluate(() => ({
    job: window.__perf.job!, stale: window.__perf.stale, audit: window.__audit!,
  }));
  assert(job.end && job.cancel && job.cancelledAtStep && job.cancelledAtStep < recipe.epochs);
  assert(!job.result && !job.error && !stale && audit.terminated && !audit.calls);
  assert.equal(audit.sent, s.mode === 'B' ? expectedSent : 0);
  assert.equal(await page.locator('.download-button').count(), 0);
  assert(await start(page).isEnabled());
  return { step: job.cancelledAtStep, ms: job.end - job.cancel };
}

// Insert a valid ancillary PNG chunk. Different file bytes, same input.
function metadataCopy(bytes: Buffer) {
  const text = Buffer.from('tEXtNote\0same pixels');
  const chunk = Buffer.concat([Buffer.alloc(4), text, Buffer.alloc(4)]);
  chunk.writeUInt32BE(text.length - 4);
  chunk.writeUInt32BE(crc32(text), chunk.length - 4);
  return Buffer.concat([bytes.subarray(0, -12), chunk, bytes.subarray(-12)]);
}

export async function safety(s: Session, alternate: ReturnType<typeof alternateModel>) {
  const { page, data, ids } = s;
  await train(s, 'first', data.count);
  await train(s, 'repeat', 0);
  await verify(s);

  // Exercise the real UI settings and an in-place label/split change at
  // the Worker boundary. UUIDs and Blob identities stay the same.
  await page.locator('details.settings summary').click();
  await page.getByLabel('学習率').fill('0.02');
  await page.getByLabel('クラス1の名前').fill('gold');
  await page.evaluate(() => { window.__reassign = true; });
  const items = data.items.map(item => ({ ...item, label: 1 - item.label }));
  [items[0].split, items[4].split] = [items[4].split, items[0].split];
  await train({ ...s, data: { ...data, items } }, 'settings', 0, 'settings');
  assert.notEqual(s.proofs.settings.modelSha256, s.proofs['12'].modelSha256);
  await page.evaluate(() => { window.__reassign = false; });
  await page.getByLabel('学習率').fill('0.01');
  await page.getByLabel('クラス1の名前').fill(recipe.labels[0]);

  alternate.use(true);
  await train({ ...s, hash: alternate.hash }, 'switch', data.count, 'switch');
  await verify(s, 'switch');
  alternate.use(false);
  await train(s, 'original', data.count);

  s.phase('replace');
  const revision = await page.evaluate(() => window.__perf.commits.at(-1)!.revision);
  const [first, ...rest] = data.items;
  await page.getByLabel(first.name + 'を削除', { exact: true }).click();
  await ready(page, data.count - 1);
  const { bytes, inputSha256 } = fixture(64);
  const image = { name: first.name, mimeType: 'image/png', buffer: bytes };
  await page.getByLabel('クラス1の学習用画像を追加').setInputFiles(image);
  await ready(page, data.count);
  assert.equal(await page.locator('.download-button').count(), 0);
  const changed = { ...data, items: [...rest, { ...first, sha256: sha(bytes), inputSha256, size: bytes.length }] };
  const saved = await committed(page, changed, revision);
  assert.deepEqual(saved.ids.slice(0, -1), ids.slice(1));
  const updated = { ...s, data: changed, ids: saved.ids };

  s.phase('duplicate');
  const duplicate = metadataCopy(bytes);
  assert.notEqual(sha(duplicate), sha(bytes));
  await page.getByLabel('クラス1の評価用画像を追加').setInputFiles({ ...image, name: 'copy.png', buffer: duplicate });
  await ready(page, data.count + 1);
  await start(page).click();
  await page.getByRole('alert').filter({ hasText: '同一の画像が重複' }).waitFor();
  const rejected = await page.evaluate(() => window.__audit!);
  assert(rejected.terminated && rejected.received === 0 && !await page.locator('.download-button').count());
  assert.equal(rejected.calls?.frozen, s.mode === 'A' ? data.count : 1);
  assert.equal(rejected.sent, s.mode === 'A' ? 0 : data.count - 1);
  await page.getByLabel('copy.pngを削除', { exact: true }).click();
  await ready(page, data.count);

  const interruption = await cancel(updated, data.count - 1);
  // A failed job and a cancelled job both extracted the changed image.
  // Neither may publish it. The retry also receives deliberately late replies.
  await train(updated, 'changed', 1, 'changed');
  assert.equal(await page.evaluate(() => window.__injected), true);
  assert.notEqual(s.proofs.changed.modelSha256, s.proofs['12'].modelSha256);
  await verify(updated, 'changed');

  s.phase('reload');
  await page.reload();
  await ready(page, data.count);
  const group = (i: Dataset['items'][number]) => 2 * i.label + Number(i.split === 'test');
  await checkRestored(page, { ...changed, items: [...changed.items].sort((a, b) => group(a) - group(b)) });
  await train(updated, 'restored', data.count, 'changed');
  return { interruption, alternateSha256: alternate.hash, duplicateRejected: true, lateRepliesIgnored: true };
}
