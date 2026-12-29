import { test, expect, type Page } from '@playwright/test';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { strFromU8, unzipSync } from 'fflate';
import { storedDraft } from './draft-storage';

async function download(page: Page, name: string) {
  const pending = page.waitForEvent('download');
  await page.getByRole('button', { name }).click();
  return readFile(await (await pending).path());
}

async function train(page: Page) {
  await page.getByRole('button', { name: '学習してONNXを作成' }).click();
  await expect(page.getByRole('heading', { name: '評価画像を確認' })).toBeVisible({ timeout: 150_000 });
}

async function squares(page: Page, count: number) {
  const images = await page.evaluate(count => Array.from({ length: count }, (_, i) => {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 48;
    const ctx = canvas.getContext('2d')!;
    ctx.fillStyle = `rgb(${i} 65 232)`;
    ctx.fillRect(1, 1, 46, 46);
    return canvas.toDataURL().split(',')[1];
  }), count);
  return images.map((png, i) => ({ name: `square-${i}.png`, mimeType: 'image/png', buffer: Buffer.from(png, 'base64') }));
}

test('only a confirmed evaluation label changes, including in autosave and the project ZIP', async ({ page, context, baseURL }) => {
  const unexpected: string[] = [];
  context.on('request', request => {
    const url = new URL(request.url());
    if (url.protocol.startsWith('http') && (url.origin !== new URL(baseURL!).origin || request.method() !== 'GET')) {
      unexpected.push(request.url());
    }
  });
  page.on('websocket', socket => unexpected.push(socket.url()));
  page.on('pageerror', error => unexpected.push(error.message));
  await page.goto('./');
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
  const duplicates = page.locator('#dataset').getByAltText(file.name, { exact: true });
  await expect(duplicates).toHaveCount(2);
  const [original, added] = await duplicates.evaluateAll(images => images.map(image => image.getAttribute('src')!));
  await expect.poll(async () => (await storedDraft(page))?.imageHashes.length).toBe(13);
  const before = await storedDraft(page);
  const backup = () => download(page, 'プロジェクトをバックアップ');
  const manifest = (zip: Buffer) => JSON.parse(strFromU8(unzipSync(zip)['manifest.json']));
  const expected = manifest(await backup());
  await train(page);

  const model = async () => createHash('sha256').update(await download(page, 'モデル一式をダウンロード')).digest('hex');
  const digest = await model();
  await page.getByLabel('判定する画像を選択').setInputFiles(file);
  const trial = page.locator('.try-prediction');
  await expect(trial).toContainText('寒色', { timeout: 30_000 });
  const evaluation = page.getByRole('region', { name: '評価画像を確認' });
  const open = evaluation.getByRole('button', { name: '評価画像5の正解ラベルを訂正' });
  const dialog = page.getByRole('dialog', { name: '正解ラベルを訂正' });
  const choice = dialog.getByRole('radio', { name: '寒色' });
  const confirm = dialog.getByRole('button', { name: '訂正を確定' });
  await expect(open).toBeVisible();
  await evaluation.screenshot({ path: 'artifacts/browser/label-before.png' });
  await open.click();
  await expect(dialog.getByRole('img')).toHaveAttribute('src', added);
  await expect(dialog.getByText(/評価画像が0枚/)).toHaveCount(0);
  await expect(choice).not.toBeChecked();
  await expect(confirm).toBeDisabled();
  await choice.check();
  await page.keyboard.press('Escape');
  await expect(open).toBeFocused();
  await open.click();
  await expect(confirm).toBeDisabled();
  await dialog.getByRole('button', { name: 'キャンセル' }).click();
  expect(await model()).toBe(digest);
  await expect(trial).toContainText('寒色');
  expect(await storedDraft(page)).toEqual(before);

  await open.click();
  await choice.check();
  await dialog.screenshot({ path: 'artifacts/browser/label-confirm.png' });
  await page.setViewportSize({ width: 390, height: 844 });
  await dialog.screenshot({ path: 'artifacts/browser/label-narrow.png' });
  await confirm.click();
  await expect(evaluation).toHaveCount(0);
  await expect(page.locator('#result-heading')).toBeFocused();
  await expect(trial).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'モデル一式をダウンロード' })).toHaveCount(0);
  await expect(page.locator('#training').getByRole('status')).toContainText('正解ラベルを訂正しました');
  await expect(page.locator('.dataset-totals strong')).toHaveText(['2', '8', '5']);
  await expect(page.getByRole('list', { name: '暖色の評価用画像' }).getByAltText(file.name)).toHaveAttribute('src', original);
  await expect(page.getByRole('list', { name: '寒色の評価用画像' }).getByAltText(file.name)).toHaveAttribute('src', added);
  await expect.poll(() => storedDraft(page)).toEqual({ ...before, revision: before!.revision + 1 });

  const corrected = await backup();
  expect(expected.images.at(-1)).toMatchObject({ name: file.name, label: 0, split: 'test' });
  expected.images.at(-1).label = 1;
  expect(manifest(corrected)).toEqual(expected);
  await page.reload();
  await expect(page.getByRole('list', { name: '寒色の評価用画像' }).getByAltText(file.name)).toHaveCount(1);
  expect(manifest(await backup())).toEqual(expected);
  // Replace the data so restoring the ZIP must actually recover the corrected label.
  page.once('dialog', dialog => dialog.accept());
  await page.getByRole('button', { name: 'サンプルで試す' }).click();
  await expect(page.getByText('12 / 64 枚')).toBeVisible();
  page.once('dialog', dialog => dialog.accept());
  await page.getByLabel('プロジェクトZIPを選択').setInputFiles({
    name: 'corrected.zip', mimeType: 'application/zip', buffer: corrected,
  });
  await expect(page.getByText('13 / 64 枚')).toBeVisible();
  expect(manifest(await backup())).toEqual(expected);
  await train(page);
  await expect(evaluation.locator('.evaluation-totals dd')).toHaveText(['2 / 2 枚', '3 / 3 枚']);
  await expect(evaluation.getByText('誤分類はありません。')).toBeVisible();
  await evaluation.screenshot({ path: 'artifacts/browser/label-retrained.png' });
  expect(unexpected).toEqual([]);
});

test('warns before moving the last evaluation image at capacity and keeps the training guard', async ({ page }) => {
  await page.goto('./');
  await page.getByRole('button', { name: 'サンプルで試す' }).click();
  await page.getByRole('button', { name: 'warm-6.pngを削除' }).click();
  await expect(page.getByText('11 / 64 枚')).toBeVisible();
  await page.getByLabel('クラス2の学習用画像を追加').setInputFiles(await squares(page, 53));
  await expect(page.getByText('64 / 64 枚')).toBeVisible();
  await train(page);
  const evaluation = page.getByRole('region', { name: '評価画像を確認' });
  await evaluation.getByRole('button', { name: /すべて/ }).click();
  await evaluation.getByRole('button', { name: '評価画像1の正解ラベルを訂正' }).click();
  const dialog = page.getByRole('dialog', { name: '正解ラベルを訂正' });
  await expect(dialog).toContainText('「暖色」の評価画像が0枚になります');
  await expect(dialog).toContainText('上限の64枚');
  await dialog.getByRole('radio', { name: '寒色' }).check();
  await dialog.getByRole('button', { name: '訂正を確定' }).click();
  await expect(page.locator('#result-heading')).toBeFocused();
  await expect(page.getByRole('button', { name: '学習してONNXを作成' })).toBeDisabled();
  await expect(page.locator('.readiness-note')).toContainText('評価用を1枚ずつ以上');
  await expect(page.locator('.dataset-totals strong')).toHaveText(['2', '61', '3']);
  await expect(page.getByRole('list', { name: '寒色の評価用画像' }).getByAltText('warm-5.png')).toHaveCount(1);
  const add = page.getByLabel('クラス1の評価用画像を追加');
  await expect(add).toBeDisabled();
  await page.getByRole('button', { name: 'square-0.pngを削除', exact: true }).click();
  await expect(add).toBeEnabled();
});

test('uses the matrix class numbers to distinguish correction targets with identical spoken names', async ({ page }) => {
  await page.goto('./');
  await page.getByRole('button', { name: 'サンプルで試す' }).click();
  await expect(page.getByText('12 / 64 枚')).toBeVisible();
  await page.getByRole('button', { name: /クラスを追加/ }).click();
  await page.getByLabel('クラス2の名前').fill('B 2');
  await page.getByLabel('クラス3の名前').fill('B  2');
  const files = await squares(page, 2);
  for (const [index, split] of ['学習用', '評価用'].entries()) {
    const input = page.getByLabel(`クラス3の${split}画像を追加`);
    await expect(input).toBeEnabled();
    await input.setInputFiles(files[index]);
    await expect(page.getByText(split === '学習用' ? '13 / 64 枚' : '14 / 64 枚')).toBeVisible();
  }
  await train(page);
  const evaluation = page.getByRole('region', { name: '評価画像を確認' });
  const matrix = evaluation.getByRole('table', { name: '混同行列' });
  const cell = matrix.getByRole('row').nth(1).getByRole('button', { disabled: false }).first();
  await cell.click();
  const row = evaluation.getByRole('listitem').first();
  const preview = await row.getByRole('img').getAttribute('src');
  const edit = row.getByRole('button', { name: /正解ラベルを訂正/ });
  const dialog = page.getByRole('dialog', { name: '正解ラベルを訂正' });
  await edit.press('Enter');
  await expect(dialog).toContainText('現在の正解 #1 暖色');
  await expect(dialog.getByRole('radio', { name: '#2 B 2', exact: true })).toBeVisible();
  const third = dialog.getByRole('radio', { name: '#3 B 2', exact: true });
  await third.check();
  await page.keyboard.press('Escape');
  await expect(cell).toHaveAttribute('aria-pressed', 'true');
  await expect(edit).toBeFocused();
  await edit.press('Enter');
  await expect(third).not.toBeChecked();
  await third.check();
  await dialog.getByRole('button', { name: '訂正を確定' }).click();
  await expect(matrix).toHaveCount(0);
  const target = page.getByRole('article').filter({ has: page.getByLabel('クラス3の名前') });
  await expect(target.getByAltText(/^warm-/)).toHaveAttribute('src', preview!);
  const zip = unzipSync(await download(page, 'プロジェクトをバックアップ'));
  expect(JSON.parse(strFromU8(zip['manifest.json'])).labels).toEqual(['暖色', 'B 2', 'B  2']);
});
