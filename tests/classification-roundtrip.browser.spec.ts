import { expect, test, type Page } from '@playwright/test';
import { createHash } from 'node:crypto';
import { readFile, readdir } from 'node:fs/promises';
import { strFromU8, unzipSync } from 'fflate';
import type { Prediction, Sample } from '../src/protocol';

const sha256 = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');
const modelButton = 'モデル一式をダウンロード';
type ImageMeta = Omit<Sample, 'file'> & { sha256: string };
type Draft = { revision: number; labels: string[]; epochs: string; learningRate: string; images: ImageMeta[] };
type Observed = Window & { evaluationPredictions?: Prediction[] };

// Unlike storedDraft(), include the assignment of each image. Only metadata leaves the page.
function draft(page: Page) {
  return page.evaluate(() => new Promise<Draft | null>((resolve, reject) => {
    const open = indexedDB.open('open-vision-builder-classification-draft-v1');
    open.onerror = () => reject(open.error);
    open.onsuccess = () => {
      const db = open.result;
      const tx = db.transaction('drafts');
      const record = tx.objectStore('drafts').get('current');
      tx.onabort = () => { db.close(); reject(tx.error); };
      tx.oncomplete = () => {
        db.close();
        if (!record.result) return resolve(null);
        const { revision, labels, epochs, learningRate, images } = record.result;
        resolve({ revision, labels, epochs, learningRate,
          images: images.map(({ file, ...meta }: ImageMeta & { file: Blob }) => meta) });
      };
    };
  }));
}

async function download(page: Page, name: string) {
  const pending = page.waitForEvent('download');
  await page.getByRole('button', { name }).click();
  return readFile(await (await pending).path());
}

async function backup(page: Page) {
  const buffer = await download(page, 'プロジェクトをバックアップ');
  const files = unzipSync(buffer);
  const manifest = JSON.parse(strFromU8(files['manifest.json']));
  for (const image of manifest.images) expect(sha256(files[image.path])).toBe(image.sha256);
  return { buffer, manifest };
}

// The UI rounds scores. Observe the real export verification result before formatting.
function observePredictions() {
  window.Worker = class extends Worker {
    constructor(...args: ConstructorParameters<typeof Worker>) {
      super(...args);
      this.addEventListener('message', ({ data }) => {
        if (data.type === 'result') (window as Observed).evaluationPredictions = structuredClone(data.summary.predictions);
      });
    }
  };
}

async function train(page: Page, project: Draft, correct: number) {
  await page.getByRole('button', { name: '学習してONNXを作成' }).click();
  await expect(page.getByText(`${correct} / 5枚が正解`, { exact: true })).toBeVisible({ timeout: 150_000 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  const zip = await download(page, modelButton);
  const files = unzipSync(zip);
  const report = JSON.parse(strFromU8(files['report.json']));
  const model = sha256(files['model.onnx']);
  expect(report.artifact.sha256).toBe(model);
  expect(report.metrics).toMatchObject({ trainingCount: 8, testCount: 5, accuracy: correct / 5 });
  expect(report.training).toMatchObject({ epochsCompleted: Number(project.epochs), learningRate: Number(project.learningRate) });
  // The exported model is reloaded for the reference input and all five evaluation images.
  expect(report.verification.export).toMatchObject({ passed: true, images: 6 });
  // Compare all prediction values by image ID, independently of extra Worker metadata.
  const predictions = await page.evaluate(() => ((window as Observed).evaluationPredictions ?? [])
    .map(({ id, actual, predicted, scores }) => ({ id, actual, predicted, scores })));
  const expected = project.images.filter(i => i.split === 'test').map(i => ({ id: i.id, actual: i.label }));
  expect(predictions).toMatchObject(expected);
  for (const prediction of predictions) expect(prediction.scores).toHaveLength(project.labels.length);
  return { zip: sha256(zip), model, predictions };
}

async function prepareImages(page: Page) {
  await page.getByRole('button', { name: 'サンプルで試す' }).click();
  await expect(page.getByText('12 / 64 枚')).toBeVisible();
  const png = await page.evaluate(() => {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 112;
    const ctx = canvas.getContext('2d')!;
    ctx.fillStyle = '#2764c7';
    ctx.fillRect(16, 16, 80, 80);
    return canvas.toDataURL().split(',')[1];
  });
  const file = { name: 'warm-5.png', mimeType: 'image/png', buffer: Buffer.from(png, 'base64') };
  const input = page.getByLabel('クラス1の評価用画像を追加');
  await expect(input).toBeEnabled();
  await input.setInputFiles(file);
  const duplicates = page.locator('#dataset').getByAltText(file.name);
  await expect(duplicates).toHaveCount(2);
  const added = (await duplicates.last().getAttribute('src'))!;
  await expect.poll(async () => (await draft(page))?.images.length).toBe(13);
  const before = (await draft(page))!;
  const addedHash = sha256(file.buffer);
  const target = before.images.find(image => image.sha256 === addedHash)!;
  expect(target).toMatchObject({ name: file.name, label: 0, split: 'test' });
  return { before, target, added };
}

test.use({ trace: 'off', serviceWorkers: 'block' });

for (const viewport of [{ width: 1280, height: 900 }, { width: 390, height: 844 }]) {
  test(`a corrected evaluation label survives transfer without changing predictions (${viewport.width}px)`, async ({ page, browser, baseURL }) => {
    const files = await readdir('dist', { recursive: true });
    const allowed = new Set(['', 'build-info.json', ...files].map(path => new URL(path, baseURL).href));
    const backbone = 'models/mobilenetv4-small/backbone.onnx';
    const hash = sha256(await readFile('dist/' + backbone));
    const modelURL = new URL(backbone + '?sha256=' + hash, baseURL).href;
    allowed.add(modelURL);
    const loaded = new Set<Page>();
    const unexpected: string[] = [];
    const start = async (tab: Page) => {
      await tab.setViewportSize(viewport);
      await tab.context().route('**/*', route => {
        const req = route.request();
        if (req.url() === modelURL) loaded.add(tab);
        if (req.method() === 'GET' && !req.postDataBuffer() && allowed.has(req.url())) return route.continue();
        unexpected.push(req.method());
        return route.abort();
      });
      await tab.context().routeWebSocket('**/*', socket => { unexpected.push('WebSocket'); return socket.close(); });
      tab.on('pageerror', error => unexpected.push(error.name));
      await tab.addInitScript(observePredictions);
      expect((await tab.context().storageState({ indexedDB: true })).origins).toEqual([]);
      await tab.goto('./');
      // A fresh profile can commit the empty project before the ZIP is selected.
      await expect(tab.locator('.local-storage-status')).toContainText('このブラウザに保存済み');
      const empty = await draft(tab);
      expect(empty?.images).toEqual([]);
      return empty!.revision;
    };

    await page.clock.install();
    await start(page);
    const { before, target, added } = await prepareImages(page);
    const first = await train(page, before, 4);
    expect(first.predictions.find(p => p.id === target.id)).toMatchObject({ actual: 0, predicted: 1 });

    const evaluation = page.getByRole('region', { name: '評価画像を確認' });
    const cell = evaluation.getByRole('button', { name: '正解 暖色、予測 寒色、1枚' });
    await cell.click();
    const edit = evaluation.getByRole('listitem').getByRole('button', { name: /正解ラベルを訂正/ });
    const dialog = page.getByRole('dialog', { name: '正解ラベルを訂正' });
    const choice = dialog.getByRole('radio', { name: '寒色' });
    await edit.click();
    await expect(dialog.getByRole('img')).toHaveAttribute('src', added);
    await choice.check();
    await dialog.getByRole('button', { name: 'キャンセル' }).click();
    await page.clock.runFor(1000); // Past the 700 ms autosave debounce.
    await expect(cell).toHaveAttribute('aria-pressed', 'true');
    await expect(evaluation.getByRole('listitem').getByRole('img')).toHaveAttribute('src', added);
    expect(sha256(await download(page, modelButton))).toBe(first.zip);
    expect(await draft(page)).toEqual(before);

    await edit.click();
    await choice.check();
    await dialog.getByRole('button', { name: '訂正を確定' }).click();
    await expect(evaluation).toHaveCount(0);
    await expect(page.getByRole('button', { name: modelButton })).toHaveCount(0);
    const corrected = { ...before, revision: before.revision + 1,
      images: before.images.map(image => image.id === target.id ? { ...image, label: 1 } : image) };
    await expect.poll(() => draft(page)).toEqual(corrected);
    await page.reload();
    await expect(page.locator('.local-storage-status')).toContainText('前回の作業を復元');
    await expect(page.getByRole('button', { name: modelButton })).toHaveCount(0);
    expect(await draft(page)).toEqual(corrected);
    const { buffer, manifest } = await backup(page);
    expect(manifest).toMatchObject({ labels: corrected.labels, epochs: Number(corrected.epochs),
      learningRate: Number(corrected.learningRate), images: corrected.images });

    const other = await browser.newContext({ baseURL, serviceWorkers: 'block' });
    try {
      const restored = await other.newPage();
      const emptyRevision = await start(restored);
      restored.once('dialog', dialog => dialog.accept());
      await restored.getByLabel('プロジェクトZIPを選択').setInputFiles({ name: 'project.zip', mimeType: 'application/zip', buffer });
      await expect.poll(() => draft(restored)).toEqual({ ...corrected, revision: emptyRevision + 1 });
      await expect(restored.getByRole('button', { name: modelButton })).toHaveCount(0);
      expect((await backup(restored)).manifest).toEqual(manifest);
      const second = await train(restored, corrected, 5);
      expect(second.model).toBe(first.model);
      expect(second.predictions).toEqual(first.predictions.map(p => p.id === target.id ? { ...p, actual: 1 } : p));
    } finally {
      await other.close();
    }
    expect(loaded.size).toBe(2); // Both isolated contexts requested the same pinned backbone.
    expect(unexpected).toEqual([]);
  });
}
