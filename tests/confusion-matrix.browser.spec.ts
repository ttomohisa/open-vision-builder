import { expect, test, type Page } from '@playwright/test';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { strFromU8, unzipSync } from 'fflate';
import { storedDraft } from './draft-storage';

async function train(page: Page) {
  await page.getByRole('button', { name: '学習してONNXを作成' }).click();
  await expect(page.getByRole('heading', { name: '評価画像を確認' })).toBeVisible({ timeout: 150_000 });
}

async function modelZip(page: Page) {
  const download = page.waitForEvent('download');
  await page.getByRole('button', { name: 'モデル一式をダウンロード' }).click();
  return readFile(await (await download).path());
}

async function modelDigest(page: Page) {
  return createHash('sha256').update(await modelZip(page)).digest('hex');
}

test('selects the right images even with duplicate names and leaves the evaluation and model intact', async ({ page }) => {
  await page.goto('./');
  await page.getByRole('button', { name: 'サンプルで試す' }).click();
  const input = page.getByLabel('クラス1の評価用画像を追加');
  await expect(page.getByText('12 / 64 枚')).toBeVisible();
  await expect(input).toBeEnabled();
  // Add a blue ring to the warm class, under the name of a correctly classified sample.
  const png = await page.evaluate(() => {
    const canvas = document.createElement('canvas');
    canvas.width = 180;
    canvas.height = 144;
    const ctx = canvas.getContext('2d')!;
    ctx.fillStyle = '#2764c7';
    ctx.beginPath();
    ctx.arc(90, 72, 56, 0, Math.PI * 2);
    ctx.arc(90, 72, 22, 0, Math.PI * 2, true);
    ctx.fill('evenodd');
    return canvas.toDataURL().split(',')[1];
  });
  await input.setInputFiles({ name: 'warm-5.png', mimeType: 'image/png', buffer: Buffer.from(png, 'base64') });
  const duplicates = page.locator('#dataset').getByAltText('warm-5.png', { exact: true });
  await expect(duplicates).toHaveCount(2);
  const [original, added] = await duplicates.evaluateAll(images => images.map(image => image.getAttribute('src')!));
  await train(page);
  const evaluation = page.getByRole('region', { name: '評価画像を確認' });
  const matrix = evaluation.getByRole('table', { name: '混同行列' });
  const rows = evaluation.getByRole('listitem');
  const all = evaluation.getByRole('button', { name: /すべて/ });
  const mistakes = evaluation.getByRole('button', { name: /誤分類のみ/ });
  const diagonal = matrix.getByRole('button', { name: '正解 暖色、予測 暖色、2枚' });
  const error = matrix.getByRole('button', { name: '正解 暖色、予測 寒色、1枚' });
  await expect(matrix.getByRole('cell')).toHaveText(['2', '1', '0', '2']);
  await expect(matrix.getByRole('button', { name: '正解 寒色、予測 暖色、0枚' })).toBeDisabled();
  await expect(mistakes).toHaveAttribute('aria-pressed', 'true');
  await expect(rows).toHaveCount(1);
  await expect.poll(async () => (await storedDraft(page))?.imageHashes.length).toBe(13);
  const draft = await storedDraft(page);
  const model = await modelDigest(page);
  const metrics = await page.locator('.result-metrics').innerText();
  const requests: string[] = [];
  page.on('request', request => {
    if (request.url().startsWith('http')) requests.push(request.url());
  });
  await all.click();
  await expect(rows).toHaveCount(5);
  await evaluation.screenshot({ path: 'artifacts/browser/matrix-before.png' });
  await mistakes.click();

  await diagonal.press('Enter');
  await expect(diagonal).toHaveAttribute('aria-pressed', 'true');
  await expect(mistakes).toHaveAttribute('aria-pressed', 'false');
  await expect(rows).toHaveCount(2);
  await expect(rows.filter({ hasText: 'warm-5.png' }).getByRole('img')).toHaveAttribute('src', original);
  await evaluation.screenshot({ path: 'artifacts/browser/matrix-diagonal.png' });
  await error.click();
  await expect(diagonal).toHaveAttribute('aria-pressed', 'false');
  await expect(error).toHaveAttribute('aria-pressed', 'true');
  await expect(rows).toHaveCount(1);
  await expect(rows.getByRole('img')).toHaveAttribute('src', added);
  await expect(evaluation.getByRole('status')).toHaveText('正解 暖色 → 予測 寒色 · 1枚');
  const zoom = rows.getByRole('button', { name: '評価画像5を拡大' });
  await expect(zoom).toBeVisible();
  await expect(evaluation.locator('.evaluation-totals dd')).toHaveText(['2 / 3 枚', '2 / 2 枚']);
  await evaluation.screenshot({ path: 'artifacts/browser/matrix-selected.png' });
  await page.setViewportSize({ width: 390, height: 844 });
  await evaluation.screenshot({ path: 'artifacts/browser/matrix-narrow.png' });
  await zoom.click();
  await expect(rows.getByRole('button', { name: '評価画像5を縮小' })).toBeVisible();
  await evaluation.getByRole('button', { name: '選択を解除' }).click();
  await expect(error).toBeFocused();
  await expect(all).toHaveAttribute('aria-pressed', 'true');
  await expect(rows).toHaveCount(5);
  await expect(zoom).toBeVisible();
  await diagonal.click();
  await mistakes.click();
  await expect(matrix.getByRole('button', { pressed: true })).toHaveCount(0);
  await expect(rows).toHaveCount(1);
  await error.press('Space');
  await error.press('Space');
  await expect(rows).toHaveCount(5);
  await expect(matrix.getByRole('cell')).toHaveText(['2', '1', '0', '2']);
  expect(await page.locator('.result-metrics').innerText()).toBe(metrics);
  expect(await modelDigest(page)).toBe(model);
  expect(await storedDraft(page)).toEqual(draft);
  expect(requests).toEqual([]);

  await diagonal.click();
  await train(page);
  await expect(mistakes).toHaveAttribute('aria-pressed', 'true');
  await expect(matrix.getByRole('button', { pressed: true })).toHaveCount(0);
  await expect(rows).toHaveCount(1);
  await page.getByLabel('クラス1の名前').fill('新しいクラス');
  await expect(matrix).toHaveCount(0);
});

test('distinguishes class names that browsers display with the same spaces', async ({ page }) => {
  await page.goto('./');
  await page.getByRole('button', { name: 'サンプルで試す' }).click();
  await expect(page.getByText('12 / 64 枚')).toBeVisible();
  await page.getByLabel('クラス1の名前').fill('B 2');
  await page.getByLabel('クラス2の名前').fill('B  2');
  await train(page);

  const evaluation = page.getByRole('region', { name: '評価画像を確認' });
  const matrix = evaluation.getByRole('table', { name: '混同行列' });
  await expect(matrix.getByRole('rowheader')).toHaveText(['#1', '#2']);
  expect(await evaluation.locator('.evaluation-totals dt').allInnerTexts()).toEqual(['#1 B 2', '#2 B  2']);
  await matrix.getByRole('button', { name: '正解 #2 B 2、予測 #2 B 2、2枚' }).click();
  await expect(evaluation.getByRole('status')).toHaveText('正解 #2 B 2 → 予測 #2 B 2 · 2枚');
  await expect(evaluation.getByRole('listitem')).toHaveCount(2);
  await expect(evaluation.getByRole('listitem').first().locator('dd').first()).toHaveText('#2 B 2');
  const labels = unzipSync(await modelZip(page), { filter: file => file.name === 'labels.json' });
  expect(JSON.parse(strFromU8(labels['labels.json']))).toEqual(['B 2', 'B  2']);
});

test('keeps all eight classes distinct and selectable at a narrow width', async ({ page }) => {
  await page.goto('./');
  const labels = ['赤色のサンプル画像・明', '赤色のサンプル画像・暗', '黄', '緑', '水色', '青', '紫', '桃'];
  for (const [i, label] of labels.entries()) {
    if (i >= 2) await page.getByRole('button', { name: /クラスを追加/ }).click();
    await page.getByLabel(`クラス${i + 1}の名前`).fill(label);
    for (const split of ['学習用', '評価用']) {
      const png = await page.evaluate(({ i, split }) => {
        const canvas = document.createElement('canvas');
        canvas.width = canvas.height = 48;
        const ctx = canvas.getContext('2d')!;
        ctx.fillStyle = `hsl(${i * 45} 70% 50%)`;
        ctx.fillRect(0, 0, 48, split === '学習用' ? 44 : 46);
        return canvas.toDataURL().split(',')[1];
      }, { i, split });
      const input = page.getByLabel(`クラス${i + 1}の${split}画像を追加`);
      await expect(input).toBeEnabled();
      await input.setInputFiles({ name: 'color.png', mimeType: 'image/png', buffer: Buffer.from(png, 'base64') });
      const count = i * 2 + (split === '学習用' ? 1 : 2);
      await expect(page.getByText(`${count} / 64 枚`, { exact: true })).toBeVisible();
    }
  }
  await train(page);
  const evaluation = page.getByRole('region', { name: '評価画像を確認' });
  const matrix = evaluation.getByRole('table', { name: '混同行列' });
  await expect(matrix.getByRole('cell')).toHaveCount(64);
  await expect(matrix.getByRole('button', { disabled: false })).toHaveCount(8);
  await expect(matrix.getByRole('rowheader')).toHaveCount(8);
  await expect(matrix.getByRole('columnheader', { name: '予測 #2 赤色のサンプル画像・暗' })).toBeVisible();
  await evaluation.screenshot({ path: 'artifacts/browser/matrix-eight.png' });
  await page.setViewportSize({ width: 390, height: 844 });
  const last = matrix.getByRole('row').last().getByRole('button', { disabled: false });
  await last.press('Enter');
  await expect(evaluation.getByRole('listitem')).toHaveCount(1);
  await expect(evaluation.getByRole('listitem').locator('dd').first()).toHaveText('#8 桃');
  await expect(last).toBeInViewport({ ratio: 1 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await evaluation.screenshot({ path: 'artifacts/browser/matrix-eight-narrow.png' });
});
