import assert from 'node:assert/strict';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import type { Page } from '@playwright/test';
import { unzipSync } from 'fflate';
import { counts, fixture, recipe, sha, split } from './fixtures.ts';

export function prepareImages(directory: string) {
  mkdirSync(directory);
  const images = split(64).map(row => {
    const { bytes, inputSha256 } = fixture(row.index);
    writeFileSync(join(directory, row.name), bytes, { flag: 'wx' });
    return { ...row, size: bytes.length, inputSha256, sha256: sha(bytes) };
  });
  assert.equal(new Set(images.map(image => image.inputSha256)).size, 64);
  return counts.map(count => {
    const items = split(count).map(row => images.find(image => image.index === row.index)!);
    const train = items.filter(row => row.split === 'train').length;
    const bytes = items.reduce((sum, item) => sum + item.size, 0);
    return { count, train, test: count - train, bytes, sha256: sha(JSON.stringify(items)), items };
  });
}
export type Dataset = ReturnType<typeof prepareImages>[number];

export async function ready(page: Page, count: number) {
  await page.waitForFunction(n => document.querySelector('.class-name input:enabled') &&
    document.querySelectorAll('.thumbnail-list li').length === n, count);
}

export async function importImages(page: Page, dir: string, data: Dataset, autosave: boolean) {
  let count = 0;
  for (const [label, name] of recipe.labels.entries()) {
    await page.getByLabel(`クラス${label + 1}の名前`).fill(autosave && !label ? 'initial' : name);
    for (const group of ['train', 'test']) {
      const files = data.items.filter(item => item.label === label && item.split === group);
      const title = group === 'train' ? '学習用' : '評価用';
      await page.getByLabel(`クラス${label + 1}の${title}画像を追加`).setInputFiles(files.map(item => join(dir, item.name)));
      count += files.length;
      await ready(page, count);
    }
  }
  const times = await page.evaluate(() => window.__perf.imports);
  assert.equal(times.length, 4);
  return times.reduce((a, b) => a + b);
}

export async function storage(page: Page) {
  return page.evaluate(async () => {
    const estimate = await navigator.storage?.estimate().catch(() => null);
    return { usage: estimate?.usage ?? null, quota: estimate?.quota ?? null,
      persisted: await navigator.storage?.persisted().catch(() => null) ?? null };
  });
}

type Snapshot = {
  revision?: number; labels: string[]; epochs: number | string; learningRate: number | string;
  images: { name: string; size: number; label: number; split: string; id: string; sha256: string; path: string }[];
};

function checkSnapshot(value: Snapshot, data: Dataset, firstLabel: string) {
  assert.deepEqual(value.labels, [firstLabel, recipe.labels[1]]);
  assert.equal(Number(value.epochs), recipe.epochs);
  assert.equal(Number(value.learningRate), recipe.learningRate);
  assert.equal(value.images.length, data.count);
  for (const [i, image] of value.images.entries()) {
    const expected = data.items[i];
    for (const key of ['name', 'size', 'label', 'split', 'sha256'] as const) assert.equal(image[key], expected[key]);
  }
  return value.images.map(image => image.id);
}

export function checkZip(path: string, data: Dataset) {
  const files = unzipSync(readFileSync(path));
  const snapshot = JSON.parse(new TextDecoder().decode(files['manifest.json']));
  const ids = checkSnapshot(snapshot, data, recipe.labels[0]);
  for (const image of snapshot.images) assert.equal(sha(files[image.path]), image.sha256);
  return ids;
}

// Wait for completion of the actual full snapshot, then read the committed
// record back independently. A previous "saved" notice cannot satisfy this.
export async function committed(page: Page, data: Dataset, previous = 0) {
  const event = await page.waitForFunction(({ count, previous }) => {
    const state = window.__perf;
    const commit = state.commits.find(c => c.count === count && c.revision > previous);
    if (commit) return { ...commit, changed: previous ? state.edit : state.ready };
  }, { count: data.count, previous });
  const value = await event.jsonValue();
  assert(value);
  const { revision, complete, start, changed } = value;
  assert(changed > 0 && start >= changed && complete >= start);
  const snapshot = await page.evaluate(() => new Promise<Snapshot>((resolve, reject) => {
    const open = indexedDB.open('open-vision-builder-classification-draft-v1', 1);
    open.onerror = () => reject(open.error);
    open.onsuccess = () => {
      const db = open.result;
      const tx = db.transaction('drafts');
      const read = tx.objectStore('drafts').get('current');
      tx.oncomplete = () => {
        db.close();
        const { labels, images, revision, epochs, learningRate } = read.result;
        resolve({ labels, revision, epochs, learningRate, images: images.map(({ file, ...meta }: { file: Blob }) => meta) });
      };
      tx.onabort = () => { db.close(); reject(tx.error); };
    };
  }));
  assert.equal(snapshot.revision, revision);
  const ids = checkSnapshot(snapshot, data, previous ? recipe.labels[0] : 'initial');
  return { ids, revision, save: complete - changed, put: complete - start };
}

// Read the actual restored preview Blobs in the page. Send only hashes back
// to the local test process. This verification is outside the timed interval.
export async function checkRestored(page: Page, data: Dataset) {
  const result = await page.evaluate(async () => {
    const labels = [...document.querySelectorAll<HTMLInputElement>('.class-name input')].map(el => el.value);
    const [epochs, learningRate] = [...document.querySelectorAll<HTMLInputElement>('.settings input')].map(el => +el.value);
    const images = [];
    for (const [label, card] of [...document.querySelectorAll('.class-card')].entries()) {
      for (const split of ['train', 'test']) {
        for (const img of card.querySelectorAll<HTMLImageElement>('.' + split + ' img')) {
          if (!img.src.startsWith('blob:')) throw new Error('Expected a local preview');
          const hash = await crypto.subtle.digest('SHA-256', await (await fetch(img.src)).arrayBuffer());
          const sha256 = Array.from(new Uint8Array(hash), b => b.toString(16).padStart(2, '0')).join('');
          images.push({ name: img.alt, label, split, sha256 });
        }
      }
    }
    return { labels, epochs, learningRate, images };
  });
  assert.deepEqual(result, { ...recipe, images: data.items.map(({ name, label, split, sha256 }) => ({ name, label, split, sha256 })) });
  assert.equal(await page.locator('.download-button').count(), 0);
}
