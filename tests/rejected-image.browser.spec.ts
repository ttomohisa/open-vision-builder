import { expect, test, type Page } from '@playwright/test';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { storedDraft } from './draft-storage';

async function png(page: Page, name: string, width: number, height: number) {
  const data = await page.evaluate(([w, h]) => {
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    canvas.getContext('2d')!.fillRect(2, 2, 10, 10);
    return canvas.toDataURL('image/png').split(',')[1];
  }, [width, height]);
  return { name, mimeType: 'image/png', buffer: Buffer.from(data, 'base64') };
}

test('only a successful image batch replaces the saved dataset and invalidates the model and trial', async ({ page }) => {
  await page.clock.install();
  await page.goto('./');
  await page.getByRole('button', { name: 'サンプルで試す' }).click();
  await expect(page.getByText('12 / 64 枚')).toBeVisible();
  const label = page.getByLabel('クラス1の名前');
  const epochs = page.getByLabel('エポック数');
  const rate = page.getByLabel('学習率');
  await label.fill('検品用');
  await page.locator('details.settings summary').click();
  await epochs.fill('27');
  await rate.fill('0.02');
  await expect.poll(() => storedDraft(page)).toMatchObject({
    labels: ['検品用', '寒色'], epochs: '27', learningRate: '0.02',
  });
  const saved = (await storedDraft(page))!;
  expect(saved.imageHashes).toHaveLength(12);
  const previews = page.locator('#dataset .thumbnail-list img');
  const sources = () => previews.evaluateAll(images => images.map(image => image.getAttribute('src')));
  const original = await sources();

  await page.getByRole('button', { name: '学習してONNXを作成' }).click();
  const button = page.getByRole('button', { name: 'モデル一式をダウンロード' });
  await expect(button).toBeEnabled({ timeout: 150_000 });
  const downloadModel = async () => {
    const download = page.waitForEvent('download');
    await button.click();
    return readFile(await (await download).path());
  };
  const before = await downloadModel();
  await page.getByLabel('判定する画像を選択').setInputFiles(await png(page, 'trial.png', 19, 19));
  const trial = page.locator('.try-output');
  await expect(trial).toBeVisible({ timeout: 30_000 });
  const prediction = await trial.innerText();
  const preview = await trial.getByAltText('選んだ画像').getAttribute('src');

  // Only change the reported sizes. The 26 new files alone fit the ZIP exactly.
  await page.evaluate(() => {
    const size = Object.getOwnPropertyDescriptor(Blob.prototype, 'size')!.get!;
    Object.defineProperty(File.prototype, 'size', {
      get(this: File) {
        if (this.name === 'oversize.png') return 20 * 1024 * 1024 + 1;
        if (this.name === 'last.png') return 12 * 1024 * 1024 - 80 * 1024;
        if (this.name.startsWith('bulk-')) return 20 * 1024 * 1024;
        return size.call(this);
      },
    });
  });
  const input = page.getByLabel('クラス1の学習用画像を追加');
  const alert = page.locator('#dataset').getByRole('alert');
  const valid = await png(page, 'added.png', 24, 16);
  const large = await png(page, 'large.png', 4001, 4000);
  expect(large.buffer.length).toBeLessThan(20 * 1024 * 1024);
  const many = (count: number) => Array.from({ length: count }, (_, i) => ({ ...valid, name: 'bulk-' + i + '.png' }));
  const cases: [typeof valid[], RegExp][] = [
    [[large], /16メガピクセル|1600万画素/],
    [[{ ...valid, name: 'text.txt', mimeType: 'text/plain' }], /対応していない形式/],
    [[{ ...valid, name: 'wrong.jpg', mimeType: 'image/jpeg' }], /ヘッダー/],
    [[{ ...valid, name: 'empty.png', buffer: Buffer.alloc(0) }], /空です/],
    [[{ ...valid, name: 'oversize.png' }], /20MiB/],
    [many(53), /64枚/],
    [[...many(25), { ...valid, name: 'last.png' }], /512MiB.*枚数を減らす/],
    // Include a plausible PNG header but no pixel data, after a valid image.
    [[valid, { ...valid, name: 'broken.png', buffer: valid.buffer.subarray(0, 24) }], /broken.png.*読み込めません/],
  ];
  for (const [files, reason] of cases) {
    await test.step('reject ' + files.at(-1)!.name, async () => {
      await input.setInputFiles(files);
      await expect(alert).toContainText(reason);
      await expect(input).toBeEnabled();
      await expect(page.getByText('12 / 64 枚')).toBeVisible();
      await expect(label).toHaveValue('検品用');
      await expect(epochs).toHaveValue('27');
      await expect(rate).toHaveValue('0.02');
      expect(await sources()).toEqual(original);
      await expect(button).toBeEnabled();
      expect(await trial.innerText()).toBe(prediction);
      expect(await trial.getByAltText('選んだ画像').getAttribute('src')).toBe(preview);
      await page.clock.runFor(1_000);
      expect(await storedDraft(page)).toEqual(saved);
    });
  }
  expect((await downloadModel()).equals(before)).toBe(true);

  await input.setInputFiles(valid);
  await expect(page.getByText('13 / 64 枚')).toBeVisible();
  await expect(alert).toHaveCount(0);
  await expect(button).toHaveCount(0);
  await expect(trial).toHaveCount(0);
  const next = {
    ...saved, revision: saved.revision + 1,
    imageHashes: [...saved.imageHashes, createHash('sha256').update(valid.buffer).digest('hex')],
  };
  await expect.poll(() => storedDraft(page)).toEqual(next);
  await page.reload();
  await expect(page.getByAltText(valid.name)).toBeVisible();
  await expect(page.getByText('13 / 64 枚')).toBeVisible();
  await page.clock.runFor(1_000);
  expect(await storedDraft(page)).toEqual(next);
});

test('an existing 512 MiB draft stays editable above the ZIP image budget', async ({ page }) => {
  await page.clock.install();
  await page.goto('./');
  const input = page.getByLabel('クラス1の学習用画像を追加');
  await expect(input).toBeEnabled();
  const pixel = await png(page, 'pixel.png', 16, 16);
  const files = Array.from({ length: 26 }, (_, i) => ({ ...pixel, name: 'legacy-' + i + '.png' }));
  const sizes = Object.fromEntries(files.map(({ name }, i) => [name, (i < 25 ? 20 : 12) * 1024 * 1024]));
  // Simulate a v1 record from before the import limit. Keep real PNG bytes and
  // SHA-256 checks, but report the same synthetic sizes in the record and on reload.
  await page.evaluate(reported => {
    const put = IDBObjectStore.prototype.put;
    IDBObjectStore.prototype.put = function (value, key) {
      if (this.name === 'drafts') {
        for (const image of value.images) image.size = reported[image.name];
      }
      return put.call(this, value, key);
    };
  }, sizes);
  await input.setInputFiles(files);
  await expect.poll(async () => (await storedDraft(page))?.imageHashes.length).toBe(26);
  const saved = await storedDraft(page);
  await page.addInitScript(reported => {
    const size = Object.getOwnPropertyDescriptor(Blob.prototype, 'size')!.get!;
    Object.defineProperty(File.prototype, 'size', {
      get(this: File) { return reported[this.name] ?? size.call(this); },
    });
  }, sizes);

  await page.reload();
  await expect(page.getByText('26 / 64 枚')).toBeVisible();
  const backup = page.getByRole('button', { name: 'プロジェクトをバックアップ' });
  await expect(backup).toBeDisabled();
  await expect(page.getByRole('alert')).toContainText(/512MiB.*画像を減らして/);
  await page.clock.runFor(1_000);
  expect(await storedDraft(page)).toEqual(saved);
  await page.getByLabel('クラス1の名前').fill('復元した旧版');
  await expect.poll(async () => (await storedDraft(page))?.labels[0]).toBe('復元した旧版');
  await expect(page.locator('.local-storage-status')).not.toContainText('ZIPバックアップ');
  await page.reload();
  await expect(page.getByLabel('クラス1の名前')).toHaveValue('復元した旧版');
  await page.getByLabel('legacy-25.pngを削除').click();
  await expect(backup).toBeEnabled();
  await expect(page.getByRole('alert')).toHaveCount(0);
});
