import { test, expect } from '@playwright/test';
import { readFile } from 'node:fs/promises';
import { storedDraft } from './draft-storage';

test('rejecting an oversized image preserves the prior draft and downloadable trained model', async ({ page }) => {
  await page.goto('./');
  await page.getByRole('button', { name: 'サンプルで試す' }).click();
  await expect.poll(async () => (await storedDraft(page))?.imageHashes.length).toBe(12);
  const saved = await storedDraft(page);
  await page.getByRole('button', { name: '学習してONNXを作成' }).click();
  const button = page.getByRole('button', { name: 'モデル一式をダウンロード' });
  await expect(button).toBeEnabled({ timeout: 150_000 });
  const downloadModel = async () => {
    const download = page.waitForEvent('download');
    await button.click();
    return readFile(await (await download).path());
  };
  const before = await downloadModel();

  // Valid PNG, under the file byte limit but over the 16,000,000 pixel limit.
  const png = await page.evaluate(() => {
    const canvas = document.createElement('canvas');
    canvas.width = 4001;
    canvas.height = 4000;
    return canvas.toDataURL('image/png').split(',')[1];
  });
  const file = { name: 'large.png', mimeType: 'image/png', buffer: Buffer.from(png, 'base64') };
  expect(file.buffer.length).toBeLessThan(20 * 1024 * 1024);
  await page.clock.install();
  await page.getByLabel('クラス1の学習用画像を追加').setInputFiles(file);
  await expect(page.getByRole('alert')).toContainText(/16メガピクセル|1600万画素/);
  await expect(page.getByText('12 / 64 枚')).toBeVisible();
  await page.clock.runFor(1_000);
  expect(await storedDraft(page)).toEqual(saved);
  await expect(button).toBeEnabled({ timeout: 3_000 });
  expect((await downloadModel()).equals(before)).toBe(true);
});
