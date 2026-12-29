import assert from 'node:assert/strict';
import { readFileSync, statSync } from 'node:fs';
import type { Page } from '@playwright/test';
import { unzipSync } from 'fflate';
import { recipe } from '../classification-perf/fixtures.ts';
import { checkRestored, checkZip, committed, importImages, ready, storage, type Dataset } from '../classification-perf/project.ts';

type Phase = (name: string) => void;
export type Measurements = Record<string, number>;
const fields = ['id', 'name', 'label', 'split', 'synthetic', 'type', 'size', 'sha256'];

// Compare the full set of persisted fields, including unknown keys which
// #13's image/label/split/setting hash checks deliberately ignore.
async function checkDraft(page: Page) {
  const shape = await page.evaluate(async () => {
    const name = 'open-vision-builder-classification-draft-v1';
    const dbs = await indexedDB.databases();
    if (dbs.length !== 1 || dbs[0].name !== name) throw Error('Unexpected database');
    return new Promise((resolve, reject) => {
      const open = indexedDB.open(name, 1);
      open.onerror = () => reject(open.error);
      open.onsuccess = () => {
        const db = open.result;
        const tx = db.transaction('drafts');
        const store = tx.objectStore('drafts');
        const keys = store.getAllKeys(), current = store.get('current');
        tx.oncomplete = () => {
          db.close();
          const record = current.result;
          resolve({ stores: [...db.objectStoreNames], keys: keys.result, record: Object.keys(record).sort(),
            images: [...new Set(record.images.map((item: object) => Object.keys(item).sort().join(',')))] });
        };
        tx.onabort = () => { db.close(); reject(tx.error); };
      };
    });
  });
  assert.deepEqual(shape, { stores: ['drafts'], keys: ['current'],
    record: ['schemaVersion', 'labels', 'epochs', 'learningRate', 'images', 'revision', 'savedAt'].sort(),
    images: [[...fields, 'file'].sort().join(',')] });
}

export async function prepare(page: Page, data: Dataset, images: string, ms: Measurements, phase: Phase) {
  phase('import');
  ms.import = await importImages(page, images, data, true);
  phase('save');
  const first = await committed(page, data);
  ms.save = first.save;
  ms.put = first.put;
  await page.getByLabel('クラス1の名前').fill(recipe.labels[0]);
  const current = await committed(page, data, first.revision);
  assert.deepEqual(current.ids, first.ids);
  return current;
}

export async function persist(page: Page, data: Dataset, saved: Awaited<ReturnType<typeof prepare>>,
  ms: Measurements, phase: Phase, fresh: () => Promise<Page>) {
  // Repeat the exact initial -> amber edit with the trained features present.
  phase('edit');
  const label = page.getByLabel('クラス1の名前');
  await label.fill('initial');
  await page.waitForFunction(r => window.__perf.commits.some(c => c.revision === r), saved.revision + 1);
  await label.fill(recipe.labels[0]);
  const edit = await committed(page, data, saved.revision + 1);
  ms.edit = edit.save;
  ms.editPut = edit.put;
  assert.deepEqual(edit.ids, saved.ids);
  await checkDraft(page);
  const estimate = await storage(page);

  phase('backup');
  const download = page.waitForEvent('download');
  const start = performance.now();
  await page.getByRole('button', { name: 'プロジェクトをバックアップ' }).click();
  const file = await download, path = await file.path();
  ms.backup = performance.now() - start;
  assert.equal(file.suggestedFilename(), 'open-vision-project.zip');
  assert.deepEqual(checkZip(path, data), saved.ids);
  const projectBytes = statSync(path).size;
  const names: string[] = [];
  const manifest = unzipSync(readFileSync(path), { filter(file) {
    names.push(file.name);
    return file.name === 'manifest.json';
  } });
  const index = JSON.parse(new TextDecoder().decode(manifest['manifest.json']));
  assert.deepEqual(Object.keys(index).sort(), ['kind', 'schemaVersion', 'recipe', 'labels', 'epochs', 'learningRate', 'images'].sort());
  for (const item of index.images) assert.deepEqual(Object.keys(item).sort(), [...fields, 'path'].sort());
  assert.deepEqual(names.sort(), ['manifest.json', ...index.images.map((item: { path: string }) => item.path)].sort());

  phase('reload');
  const reload = performance.now();
  await page.reload();
  await ready(page, data.count);
  ms.reload = performance.now() - reload;
  await checkRestored(page, data);
  await checkDraft(page);
  assert.equal(await page.evaluate(() => window.__audit), undefined);

  phase('openZip');
  const target = await fresh(); // retain source context for the download
  phase('restore');
  target.once('dialog', dialog => dialog.accept());
  const restore = performance.now();
  await target.getByLabel('プロジェクトZIPを選択').setInputFiles(path);
  await ready(target, data.count);
  ms.restore = performance.now() - restore;
  await checkRestored(target, data);
  assert.equal(await target.evaluate(() => window.__audit), undefined);
  return { projectBytes, estimate };
}
