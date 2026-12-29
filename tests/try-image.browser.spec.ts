import { test, expect, type Page } from '@playwright/test';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { readFile, readdir, writeFile } from 'node:fs/promises';
import { strFromU8, unzipSync } from 'fflate';

declare global {
  interface Window {
    trainedModel: ArrayBuffer;
    trialLogits: number[];
    holdPrediction: boolean;
    releasePrediction?: () => void;
  }
}

async function train(page: Page) {
  await page.getByRole('button', { name: '学習してONNXを作成' }).click();
  await expect(page.getByRole('heading', { name: '新しい画像で試す' })).toBeVisible({ timeout: 150_000 });
}

async function download(page: Page, name: string) {
  const waiting = page.waitForEvent('download');
  await page.getByRole('button', { name }).click();
  return readFile(await (await waiting).path());
}

// Generated locally, with different dimensions, colours and geometry from the training set.
async function picture(page: Page, name: string, color: string) {
  const data = await page.evaluate(fill => {
    const canvas = document.createElement('canvas');
    canvas.width = 180;
    canvas.height = 144;
    const ctx = canvas.getContext('2d')!;
    ctx.fillStyle = fill;
    ctx.beginPath();
    ctx.arc(90, 72, 56, 0, Math.PI * 2);
    ctx.arc(90, 72, 22, 0, Math.PI * 2, true);
    ctx.fill('evenodd');
    return canvas.toDataURL();
  }, color);
  return { name, mimeType: 'image/png', buffer: Buffer.from(data.split(',')[1], 'base64') };
}

function compare(actual: number[], expected: number[]) {
  expect(actual).toHaveLength(expected.length);
  const errors = actual.map((value, i) => {
    expect(Number.isFinite(value) && Number.isFinite(expected[i])).toBe(true);
    const error = Math.abs(value - expected[i]);
    expect(error).toBeLessThanOrEqual(2e-4 + 1e-4 * Math.abs(expected[i]));
    return error;
  });
  return Math.max(...errors);
}

test('tries a new image locally and matches the independently downloaded classifier', async ({ page, context, baseURL }, info) => {
  const unexpected: string[] = [];
  const files = await readdir('dist', { recursive: true });
  const assets = new Set(['', 'build-info.json', ...files].map(path => new URL(path, baseURL).href));
  context.on('request', request => {
    const url = new URL(request.url());
    if (url.protocol === 'blob:' || url.protocol === 'data:') return;
    if (url.pathname.endsWith('/backbone.onnx') && /^\?sha256=[a-f0-9]{64}$/.test(url.search)) url.search = '';
    if (request.method() !== 'GET' || !assets.has(url.href)) unexpected.push(request.url());
  });
  page.on('websocket', socket => unexpected.push(socket.url()));
  page.on('pageerror', error => unexpected.push(error.message));
  await page.clock.install();
  // Inspect the real Worker messages without exposing test state in the application.
  await page.addInitScript(() => {
    window.Worker = class extends Worker {
      constructor(...args: ConstructorParameters<typeof Worker>) {
        super(...args);
        this.addEventListener('message', ({ data }) => {
          if (data.type === 'result') window.trainedModel = data.model;
          if (data.logits) window.trialLogits = Array.from(data.logits);
        });
      }
    };
  });
  await page.goto('./');
  await page.getByRole('button', { name: 'サンプルで試す' }).click();
  await expect(page.getByText('12 / 64 枚')).toBeVisible();
  // Let the sample data commit before measuring the effect of an image trial.
  const status = page.locator('.local-storage-status');
  const autosave = await status.isVisible();
  if (autosave) await expect(status).toContainText('このブラウザに保存済み');
  const storage = () => context.storageState({ indexedDB: true });
  const beforeTrial = await storage();
  if (autosave) {
    expect(beforeTrial.origins).toMatchObject([{ indexedDB: [{ name: 'open-vision-builder-classification-draft-v1' }] }]);
  }
  await train(page);
  const panel = page.locator('#result');
  const evaluation = panel.getByRole('region', { name: '評価画像を確認' });
  await expect(evaluation.getByText('誤分類はありません。')).toBeVisible();
  await expect(evaluation.locator('.evaluation-totals dd')).toHaveText(['2 / 2 枚', '2 / 2 枚']);
  await evaluation.getByRole('button', { name: /すべて/ }).click();
  await expect(evaluation.getByRole('listitem')).toHaveCount(4);
  await evaluation.getByRole('button', { name: /誤分類のみ/ }).click();
  await expect(evaluation.getByRole('listitem')).toHaveCount(0);
  const before = await download(page, 'モデル一式をダウンロード');
  const project = async () => unzipSync(await download(page, 'プロジェクトをバックアップ'));
  const original = await project();
  const metrics = await panel.locator('.result-metrics').innerText();
  const file = await picture(page, 'orange-ring.png', '#ed632e');
  await panel.screenshot({ path: 'artifacts/browser/try-before.png' });
  await page.setViewportSize({ width: 390, height: 844 });
  await panel.screenshot({ path: 'artifacts/browser/try-before-narrow.png' });
  await page.setViewportSize({ width: 1280, height: 720 });
  const chooser = page.waitForEvent('filechooser');
  await panel.getByRole('button', { name: '画像を1枚選ぶ' }).click();
  await (await chooser).setFiles(file);
  await expect(panel.getByAltText('選んだ画像')).toBeVisible({ timeout: 30_000 });
  await expect(panel.getByText(file.name)).toBeVisible();
  const scores = await panel.locator('meter').evaluateAll(nodes => nodes.map(node => (node as HTMLMeterElement).value));
  const logits = await page.evaluate(() => window.trialLogits);
  const after = await download(page, 'モデル一式をダウンロード');
  expect(after.equals(before)).toBe(true);
  const kit = unzipSync(after);
  const model = info.outputPath('model.onnx');
  const image = info.outputPath(file.name);
  const labels = info.outputPath('labels.json');
  await Promise.all([writeFile(model, kit['model.onnx']), writeFile(image, file.buffer), writeFile(labels, kit['labels.json'])]);
  const originalHash = await page.evaluate(async () =>
    Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', window.trainedModel))));
  expect(Buffer.from(originalHash).toString('hex')).toBe(createHash('sha256').update(kit['model.onnx']).digest('hex'));
  expect(Buffer.from(kit['predict.py']).equals(await readFile('public/kit/predict.py'))).toBe(true);
  const python = existsSync('.venv/bin/python') ? '.venv/bin/python' : 'python';
  const reference = JSON.parse(execFileSync(python, ['public/kit/predict.py', '--model', model,
    '--image', image, '--labels', labels], { encoding: 'utf8' }));
  const logitError = compare(logits, reference.logits);
  const scoreError = compare(scores, reference.probabilities);
  console.log({ logitError, scoreError, imageSha256: createHash('sha256').update(file.buffer).digest('hex'),
    modelSha256: createHash('sha256').update(kit['model.onnx']).digest('hex') });
  await expect(panel.locator('.try-prediction strong')).toHaveText(reference.predictedLabel);
  await expect(panel.getByRole('list', { name: 'クラス別スコア' }).locator('li span')).toHaveText(reference.labels);
  await expect(panel.locator('.try-output li strong')).toHaveText(scores.map(x => (100 * x).toFixed(1) + '%'));
  expect(await panel.locator('.result-metrics').innerText()).toBe(metrics);
  await expect(page.locator('.dataset-totals strong')).toHaveText(['2', '8', '4']);
  const saved = await project();
  expect(JSON.parse(strFromU8(saved['manifest.json'])).images).toHaveLength(12);
  expect(Object.keys(saved)).toEqual(Object.keys(original));
  for (const key of Object.keys(saved)) expect(Buffer.from(saved[key]).equals(original[key])).toBe(true);
  await panel.screenshot({ path: 'artifacts/browser/try-after.png' });
  await page.setViewportSize({ width: 390, height: 844 });
  await panel.screenshot({ path: 'artifacts/browser/try-after-narrow.png' });
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await page.clock.runFor(1_000); // Beyond the 700 ms draft debounce.
  expect(await storage()).toEqual(beforeTrial);
  await page.reload();
  await expect(page.getByRole('button', { name: 'サンプルで試す' })).toBeEnabled();
  if (autosave) {
    await expect(status).toContainText('前回の作業を復元');
    await expect(page.locator('.dataset-totals strong')).toHaveText(['2', '8', '4']);
  }
  await expect(panel.getByText(file.name)).toHaveCount(0);
  await expect(panel.locator('meter')).toHaveCount(0);
  await expect(panel.getByRole('button', { name: 'モデル一式をダウンロード' })).toHaveCount(0);
  await page.clock.runFor(1_000);
  expect(await storage()).toEqual(beforeTrial);
  expect(unexpected).toEqual([]);
});

test('rejects bad images, ignores stale predictions and releases previews and workers on edits', async ({ page }) => {
  // Hold real replies so late arrivals are deterministic even on a fast device.
  await page.addInitScript(() => {
    window.holdPrediction = true;
    window.Worker = class extends Worker {
      constructor(...args: ConstructorParameters<typeof Worker>) {
        super(...args);
        this.addEventListener('message', event => {
          if (!window.holdPrediction || !event.data.logits) return;
          window.holdPrediction = false;
          event.stopImmediatePropagation();
          window.releasePrediction = () => {
            window.releasePrediction = undefined;
            this.dispatchEvent(new MessageEvent('message', { data: event.data }));
          };
        });
      }
    };
  });
  await page.goto('./');
  await page.getByRole('button', { name: 'サンプルで試す' }).click();
  await train(page);
  const input = page.getByLabel('判定する画像を選択');
  const preview = page.getByAltText('選んだ画像');
  const trial = page.getByRole('region', { name: '新しい画像で試す' });
  const orange = await picture(page, 'orange.png', '#ed632e');
  const blue = await picture(page, 'blue.png', '#2764c7');
  await input.setInputFiles(orange);
  await page.waitForFunction(() => !!window.releasePrediction);
  await page.getByLabel('クラス1の評価用画像を追加').setInputFiles({
    name: 'empty.png', mimeType: 'image/png', buffer: Buffer.alloc(0),
  });
  await expect(page.locator('#dataset').getByRole('alert')).toContainText('empty.png');
  await expect(trial.locator('.try-pending')).toContainText(orange.name);
  await input.setInputFiles(blue);
  await expect(trial.getByText(blue.name)).toBeVisible();
  await page.evaluate(() => window.releasePrediction!());
  await expect(trial.getByText(blue.name)).toBeVisible();
  await expect(trial.locator('.try-prediction strong')).toHaveText('寒色');
  const url = await preview.getAttribute('src');
  const revoked = (src: string) => page.evaluate(link => fetch(link).then(() => false, () => true), src);
  await input.setInputFiles({ name: 'bad.png', mimeType: 'image/png', buffer: Buffer.from('broken') });
  await expect(trial.getByRole('alert')).toBeVisible();
  await expect(trial.locator('meter')).toHaveCount(0);
  await expect(preview).toHaveCount(0);
  expect(await revoked(url!)).toBe(true);
  await trial.getByRole('button', { name: '判定をクリア' }).click();
  await expect(trial.getByRole('alert')).toHaveCount(0);
  await expect.poll(() => page.workers().length).toBe(0);
  await input.setInputFiles(orange);
  await input.setInputFiles(blue);
  await input.setInputFiles(orange);
  await expect(trial.getByText(orange.name)).toBeVisible();
  await expect(trial.locator('.try-prediction strong')).toHaveText('暖色');
  const oldPreview = await preview.getAttribute('src');
  await input.setInputFiles(orange);
  await expect(preview).not.toHaveAttribute('src', oldPreview!);
  await expect(trial.getByText(orange.name)).toBeVisible();
  expect(await revoked(oldPreview!)).toBe(true);
  await page.evaluate(() => { window.holdPrediction = true; });
  await input.setInputFiles(blue);
  await page.waitForFunction(() => !!window.releasePrediction);
  await trial.getByRole('button', { name: '判定を中止' }).click();
  await page.evaluate(() => window.releasePrediction!());
  await expect(trial.getByRole('button', { name: '画像を1枚選ぶ' })).toBeFocused();
  await expect(trial.locator('meter')).toHaveCount(0);
  await expect.poll(() => page.workers().length).toBe(0);
  await page.evaluate(() => { window.holdPrediction = true; });
  await input.setInputFiles(blue);
  await page.waitForFunction(() => !!window.releasePrediction);
  await expect(trial.getByText(/判定中/)).toBeVisible();
  await train(page);
  await page.evaluate(() => window.releasePrediction!());
  await expect(preview).toHaveCount(0);
  await expect(trial.locator('meter')).toHaveCount(0);
  await expect.poll(() => page.workers().length).toBe(0);
  await input.setInputFiles(orange);
  await expect(preview).toBeVisible();
  const cleared = await preview.getAttribute('src');
  await trial.getByRole('button', { name: '判定をクリア' }).click();
  await expect(trial.getByRole('button', { name: '画像を1枚選ぶ' })).toBeFocused();
  await expect(trial.locator('meter')).toHaveCount(0);
  await expect.poll(() => page.workers().length).toBe(0);
  expect(await revoked(cleared!)).toBe(true);
  await input.setInputFiles(blue);
  await expect(preview).toBeVisible();
  const finalUrl = await preview.getAttribute('src');
  await page.getByRole('button', { name: 'warm-1.pngを削除' }).click();
  await expect(trial).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'モデル一式をダウンロード' })).toHaveCount(0);
  await expect.poll(() => page.workers().length).toBe(0);
  expect(await revoked(finalUrl!)).toBe(true);
});

test('editing a project stops inference even if the WASM module never arrives', async ({ page, context }) => {
  await page.goto('./');
  await page.getByRole('button', { name: 'サンプルで試す' }).click();
  await train(page);
  const png = await picture(page, 'waiting.png', '#ed632e');
  let blocked = false;
  let resume!: () => void;
  const pending = new Promise<void>(resolve => { resume = resolve; });
  await context.route('**/runtime/onnxruntime/*.mjs', async route => {
    blocked = true;
    await pending;
    await route.continue();
  }, { times: 1 });
  try {
    await page.getByLabel('判定する画像を選択').setInputFiles(png);
    await expect.poll(() => blocked, { timeout: 30_000 }).toBe(true);
    await expect(page.getByText(/waiting.png を判定中/)).toBeVisible();
    await expect.poll(() => page.workers().length).toBe(1);
    await page.getByLabel('クラス1の名前').fill('編集中');
    await expect(page.getByLabel('判定する画像を選択')).toHaveCount(0);
    await expect(page.getByRole('button', { name: 'モデル一式をダウンロード' })).toHaveCount(0);
    await expect.poll(() => page.workers().length, { timeout: 3_000 }).toBe(0);
  } finally {
    resume();
  }
});

test('retries with the same model after an interrupted WASM runtime load', async ({ page, context }) => {
  await page.goto('./');
  await page.getByRole('button', { name: 'サンプルで試す' }).click();
  await train(page);
  await context.route('**/runtime/onnxruntime/*.mjs', route => route.abort('failed'), { times: 1 });
  const trial = page.getByRole('region', { name: '新しい画像で試す' });
  const input = trial.getByLabel('判定する画像を選択');
  const file = await picture(page, 'retry.png', '#ed632e');
  await input.setInputFiles(file);
  await expect(trial.getByRole('alert')).toContainText('判定できませんでした');
  await expect(page.getByRole('button', { name: 'モデル一式をダウンロード' })).toBeEnabled();
  await input.setInputFiles(file);
  await expect(trial.locator('.try-prediction strong')).toHaveText('暖色', { timeout: 30_000 });
  await expect(trial.getByRole('alert')).toHaveCount(0);
});

test('joins repeated filenames by ID and counts all evaluation images per actual class', async ({ page }) => {
  await page.goto('./');
  await page.getByRole('button', { name: 'サンプルで試す' }).click();
  // Give both rings the same file name and actual label. Only the blue one should be a mistake.
  const orange = await picture(page, 'ring.png', '#ed632e');
  const blue = await picture(page, 'ring.png', '#2764c7');
  const evaluationInput = page.getByLabel('クラス1の評価用画像を追加');
  await expect(evaluationInput).toBeEnabled();
  await evaluationInput.setInputFiles([orange, blue]);
  const duplicates = page.locator('#dataset').getByAltText('ring.png', { exact: true });
  await expect(duplicates).toHaveCount(2);
  const [warmURL, coolURL] = await duplicates.evaluateAll(images => images.map(image => image.getAttribute('src')!));
  expect(warmURL).not.toBe(coolURL);
  await train(page);
  const evaluation = page.getByRole('region', { name: '評価画像を確認' });
  const totals = evaluation.locator('.evaluation-totals');
  await expect(totals.locator('dt')).toHaveText(['暖色', '寒色']);
  await expect(totals.locator('dd')).toHaveText(['3 / 4 枚', '2 / 2 枚']);
  const rows = evaluation.getByRole('listitem');
  await expect(rows).toHaveCount(1);
  await expect(rows.getByRole('img')).toHaveAttribute('src', coolURL);
  await expect(rows.getByText('ring.png')).toBeVisible();
  await expect(rows.getByText('誤分類', { exact: true })).toBeVisible();
  await page.getByLabel('判定する画像を選択').setInputFiles(blue);
  const score = page.locator('.try-highest strong');
  await expect(score).toBeVisible({ timeout: 30_000 });
  await expect(rows.locator('dd')).toHaveText(['暖色', '寒色', await score.innerText()]);
  await evaluation.screenshot({ path: 'artifacts/browser/evaluation-mistake.png' });
  await evaluation.getByRole('button', { name: /すべて/ }).click();
  await expect(rows).toHaveCount(6);
  await expect(rows.filter({ hasText: 'ring.png' })).toHaveCount(2);
  await expect(rows.filter({ hasText: 'ring.png' }).first().getByRole('img')).toHaveAttribute('src', warmURL);
  await page.setViewportSize({ width: 390, height: 844 });
  await evaluation.screenshot({ path: 'artifacts/browser/evaluation-all-narrow.png' });
  await evaluation.getByRole('button', { name: /誤分類のみ/ }).click();
  const zoom = rows.getByRole('button', { name: /拡大/ });
  const size = await zoom.evaluate(button => button.clientWidth);
  await zoom.press('Enter');
  const shrink = rows.getByRole('button', { name: /縮小/ });
  expect(await shrink.evaluate(button => button.clientWidth)).toBeGreaterThan(size);
  await evaluation.screenshot({ path: 'artifacts/browser/evaluation-zoom-narrow.png' });
  await shrink.click();
  await expect(rows).toHaveCount(1);
  await expect(totals.locator('dd')).toHaveText(['3 / 4 枚', '2 / 2 枚']);
  await expect(rows.getByRole('img')).toHaveAttribute('src', coolURL);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});
