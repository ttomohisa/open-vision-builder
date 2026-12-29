import { expect, test, type Page } from '@playwright/test';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { storedDraft } from './draft-storage';

async function train(page: Page) {
  await page.getByRole('button', { name: '学習してONNXを作成' }).click();
  await expect(page.getByRole('heading', { name: '評価画像を確認' })).toBeVisible({ timeout: 150_000 });
}

async function modelDigest(page: Page) {
  const download = page.waitForEvent('download');
  await page.getByRole('button', { name: 'モデル一式をダウンロード' }).click();
  return createHash('sha256').update(await readFile(await (await download).path())).digest('hex');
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
  await expect(page.locator('.local-storage-status')).toContainText('このブラウザに保存済み');
  const draft = await storedDraft(page);
  const model = await modelDigest(page);
  const metrics = await page.locator('.result-metrics').innerText();
  await evaluation.screenshot({ path: 'artifacts/browser/matrix-before.png' });

  await diagonal.press('Enter');
  await expect(diagonal).toHaveAttribute('aria-pressed', 'true');
  await expect(mistakes).toHaveAttribute('aria-pressed', 'false');
  await expect(rows).toHaveCount(2);
  await expect(rows.filter({ hasText: 'warm-5.png' }).getByRole('img')).toHaveAttribute('src', original);
  await error.click();
  await expect(diagonal).toHaveAttribute('aria-pressed', 'false');
  await expect(error).toHaveAttribute('aria-pressed', 'true');
  await expect(rows).toHaveCount(1);
  await expect(rows.getByRole('img')).toHaveAttribute('src', added);
  await expect(evaluation.locator('.evaluation-totals dd')).toHaveText(['2 / 3 枚', '2 / 2 枚']);
  await evaluation.screenshot({ path: 'artifacts/browser/matrix-selected.png' });
  await page.setViewportSize({ width: 390, height: 844 });
  await evaluation.screenshot({ path: 'artifacts/browser/matrix-narrow.png' });
  await evaluation.getByRole('button', { name: '選択を解除' }).click();
  await expect(all).toHaveAttribute('aria-pressed', 'true');
  await expect(rows).toHaveCount(5);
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

  await diagonal.click();
  await train(page);
  await expect(mistakes).toHaveAttribute('aria-pressed', 'true');
  await expect(matrix.getByRole('button', { pressed: true })).toHaveCount(0);
  await expect(rows).toHaveCount(1);
  await page.getByLabel('クラス1の名前').fill('新しいクラス');
  await expect(matrix).toHaveCount(0);
});
