import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { expect, test, type Locator, type Page } from '@playwright/test';
import { unzipSync } from 'fflate';
import { storedDraft } from './draft-storage';

async function dropImages(target: Locator, names: string[]) {
  const pngs = await target.page().evaluate(names => names.map((name, index) => {
    const canvas = document.createElement('canvas');
    canvas.width = index ? 50 : 180;
    canvas.height = index ? 140 : 60;
    const context = canvas.getContext('2d')!;
    context.fillStyle = name === 'green.png' ? '#32854d' : index ? '#935224' : '#4876ab';
    context.fillRect(0, 0, canvas.width, canvas.height);
    return canvas.toDataURL().split(',')[1];
  }), names);
  await target.drop({ files: names.map((name, i) => ({
    name, mimeType: 'image/png', buffer: name === 'bad.png' ? Buffer.from('invalid') : Buffer.from(pngs[i], 'base64'),
  })) });
}

const train = (page: Page) => page.getByRole('button', { name: '学習してONNXを作成' });

test('edits the class directly, adds a batch and browses the original images with the keyboard', async ({ page }) => {
  await page.goto('./');
  await page.getByLabel('クラス1の名前').fill('縦と横');
  const row = page.locator('.class-card').first();
  await dropImages(row.locator('.train input'), ['wide.png', 'tall.png']);
  const list = row.getByRole('list', { name: '縦と横の学習用画像' });
  await expect(list.locator('img')).toHaveCount(2);
  await expect(row.locator('.test img')).toHaveCount(0);
  await expect(list.getByAltText('wide.png')).toHaveCSS('object-fit', 'contain');
  const opener = list.getByRole('button', { name: /wide.pngを拡大/ });
  await opener.press('Enter');
  const dialog = page.getByRole('dialog', { name: '画像を拡大表示' });
  await expect(dialog).toContainText('縦と横');
  expect(await dialog.locator('img').getAttribute('src')).toBe(await list.getByAltText('wide.png').getAttribute('src'));
  await page.keyboard.press('ArrowRight');
  await expect(dialog.getByAltText('tall.png')).toBeVisible();
  await expect(dialog.getByRole('button', { name: '次の画像' })).toBeDisabled();
  await page.keyboard.press('ArrowLeft');
  await expect(dialog.getByAltText('wide.png')).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(dialog).toHaveCount(0);
  await expect(opener).toBeFocused();
  await expect(train(page)).toBeDisabled();
});

test('adding a class does not take focus back from the next edit', async ({ page }) => {
  await page.goto('./');
  const add = page.getByRole('button', { name: /クラスを追加/ });
  await expect(add).toBeEnabled();
  await add.evaluate(async button => {
    // Start editing an existing name before the next paint, then type after it.
    (button as HTMLButtonElement).click();
    await Promise.resolve();
    document.querySelector<HTMLInputElement>('[aria-label="クラス2の名前"]')!.select();
    await new Promise(requestAnimationFrame);
  });
  await page.keyboard.insertText('B 2');
  await expect(page.getByLabel('クラス2の名前')).toHaveValue('B 2');
  await expect(page.getByLabel('クラス3の名前')).toHaveValue('クラス3');
  await add.click();
  await expect(page.getByLabel('クラス4の名前')).toBeFocused();
});

test('keeps arrow keys working after a viewer button reaches either end', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('./');
  await page.getByRole('button', { name: 'サンプルで試す' }).click();
  const viewer = page.getByRole('dialog', { name: '画像を拡大表示' });
  for (const [start, edge, direction, back] of [
    ['warm-2.png', 'warm-1.png', '前の画像', 'ArrowRight'],
    ['cool-5.png', 'cool-6.png', '次の画像', 'ArrowLeft'],
  ]) {
    const opener = page.locator('.thumbnail').filter({ has: page.getByAltText(start) });
    await opener.click();
    const control = viewer.getByRole('button', { name: direction });
    await control.click();
    await expect(control).toBeDisabled();
    await expect(control).toBeFocused();
    await page.keyboard.press('Enter');
    await expect(viewer.getByAltText(edge)).toBeVisible();
    await page.keyboard.press(back);
    await expect(viewer.getByAltText(start)).toBeVisible();
    await page.keyboard.press('Escape');
    await expect(opener).toBeFocused();
  }
});

async function checkWidth(page: Page) {
  expect(await page.locator('.app-shell').evaluate(shell =>
    document.documentElement.scrollWidth <= innerWidth && shell.scrollWidth <= shell.clientWidth)).toBe(true);
}

// In the viewport alone is insufficient. A fixed bar could still cover the bottom of a photo or button.
async function fullyVisible(targets: Locator) {
  return targets.evaluateAll(elements => elements.filter(element => {
    const rect = element.getBoundingClientRect();
    if (!rect.width || !rect.height || rect.left < 0 || rect.top < 0 || rect.right > innerWidth || rect.bottom > innerHeight) return false;
    return [rect.top + 2, rect.bottom - 2].every(y =>
      element.contains(document.elementFromPoint(rect.left + rect.width / 2, y)));
  }).length);
}

for (const [width, height, minimum] of [[1440, 900, 12], [390, 844, 10], [320, 780, 10]]) {
  test(`keeps the image grid and training action usable at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height });
    await page.goto('./');
    const sample = page.getByRole('button', { name: 'サンプルで試す' });
    await expect(sample).toBeEnabled();
    await checkWidth(page);
    expect(await fullyVisible(train(page))).toBe(1);
    await sample.click();
    await expect(train(page)).toBeEnabled();
    const photos = page.locator('#dataset .thumbnail-list img');
    await expect(photos).toHaveCount(12);
    await photos.evaluateAll(images => Promise.all(images.map(image => (image as HTMLImageElement).decode())));
    await checkWidth(page);
    expect(await fullyVisible(photos)).toBeGreaterThanOrEqual(minimum);
    expect(await fullyVisible(train(page))).toBe(1);

    if (width === 1440) {
      const [training, evaluation] = await page.locator('.class-card').first().locator('.image-group').evaluateAll(
        parts => parts.map(part => part.getBoundingClientRect().toJSON()));
      expect(training.right).toBeLessThan(evaluation.left);
      expect(training.top).toBe(evaluation.top);
      expect(await fullyVisible(page.locator('details.settings summary, .local-storage-status'))).toBe(2);
    } else {
      const settings = page.getByRole('button', { name: '設定', exact: true });
      await settings.click();
      const epochs = page.getByLabel('エポック数');
      expect(await fullyVisible(epochs)).toBe(1);
      await epochs.fill('300');
      await expect(train(page)).toBeDisabled();
      const warning = page.getByRole('button', { name: 'エラー' });
      await warning.click();
      await expect(page.getByRole('alert')).toBeFocused();
      expect(await fullyVisible(page.getByRole('alert'))).toBe(1);
      await epochs.fill('24');
      await page.getByLabel('クラス1の名前').fill('寒色');
      await settings.click();
      await warning.click();
      await expect(page.getByRole('alert')).toContainText('重複');
      expect(await fullyVisible(page.getByRole('alert'))).toBe(1);
      await page.getByLabel('クラス1の名前').fill('幅'.repeat(80));
      await expect(train(page)).toBeEnabled();
      await checkWidth(page);
      const restore = page.getByRole('button', { name: 'バックアップを復元' });
      await restore.focus();
      expect(await fullyVisible(restore)).toBe(1);
      expect(await fullyVisible(train(page))).toBe(1);
    }
  });
}

async function download(page: Page, name: string) {
  const ready = page.waitForEvent('download');
  await page.getByRole('button', { name }).click();
  return readFile(await (await ready).path());
}

test('cancelled replacements and a bad drop preserve every class, setting, saved revision and export', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('./');
  await page.getByRole('button', { name: 'サンプルで試す' }).click();
  await expect(train(page)).toBeEnabled();
  await page.getByRole('button', { name: 'クラスを追加' }).click();
  const row = page.locator('.class-card').nth(2);
  await page.getByLabel('クラス3の名前').fill('第三のクラス');
  await dropImages(row.locator('.train'), ['wide.png', 'tall.png']);
  await expect(row.locator('.train img')).toHaveCount(2);
  await dropImages(row.locator('.test'), ['green.png']);
  await expect(train(page)).toBeEnabled();
  await page.getByRole('button', { name: '設定', exact: true }).click();
  await page.getByLabel('エポック数').fill('27');
  await page.getByLabel('学習率').fill('0.02');
  const settings = { labels: ['暖色', '寒色', '第三のクラス'], epochs: '27', learningRate: '0.02' };
  await expect.poll(() => storedDraft(page)).toMatchObject(settings);
  const saved = await storedDraft(page);
  expect(saved?.imageHashes).toHaveLength(15);

  await train(page).click();
  const model = 'モデル一式をダウンロード';
  const project = 'プロジェクトをバックアップ';
  const getModel = async () => createHash('sha256').update(await download(page, model)).digest('hex');
  // ZIP entry timestamps may vary. Compare the uncompressed manifest and every image.
  const getProject = async () => Object.entries(unzipSync(await download(page, project))).map(([path, data]) =>
    [path, createHash('sha256').update(data).digest('hex')]);
  await expect(page.getByRole('button', { name: model })).toBeEnabled({ timeout: 150_000 });
  const overview = page.locator('.result-metrics, .download-button');
  expect(await fullyVisible(overview)).toBe(2);
  await checkWidth(page);
  const metrics = await page.locator('.result-metrics').innerText();
  const images = () => page.locator('#dataset img').evaluateAll(items => items.map(item => item.getAttribute('src')));
  const original = await images();
  const beforeModel = await getModel();
  const beforeProject = await getProject();

  async function unchanged() {
    expect(await images()).toEqual(original);
    expect(await page.locator('.class-name input').evaluateAll(fields =>
      fields.map(field => (field as HTMLInputElement).value))).toEqual(settings.labels);
    await expect(page.getByLabel('エポック数')).toHaveValue(settings.epochs);
    await expect(page.getByLabel('学習率')).toHaveValue(settings.learningRate);
    expect(await page.locator('.result-metrics').innerText()).toBe(metrics);
    expect(await storedDraft(page)).toEqual(saved);
  }
  for (const [name, message] of [['クラス1を削除', /暖色.*6枚.*削除/], ['サンプルで試す', /サンプル.*置き換え/]] as const) {
    let prompt = '';
    page.once('dialog', async dialog => { prompt = dialog.message(); await dialog.dismiss(); });
    await page.getByRole('button', { name }).click();
    expect(prompt).toMatch(message);
    await unchanged();
  }
  await dropImages(row.locator('.test img'), ['additional.png', 'bad.png']);
  await expect(page.locator('#dataset').getByRole('alert')).toContainText('bad.png');
  await page.getByRole('button', { name: 'エラー' }).click();
  expect(await fullyVisible(page.getByRole('alert'))).toBe(1);
  await unchanged();
  expect(await getModel()).toEqual(beforeModel);
  expect(await getProject()).toEqual(beforeProject);
  expect(await storedDraft(page)).toEqual(saved);

  page.once('dialog', dialog => dialog.accept());
  await page.getByRole('button', { name: 'クラス1を削除' }).click();
  await expect(page.locator('#dataset img')).toHaveCount(9);
  await expect(page.getByLabel('クラス1の名前')).toHaveValue('寒色');
  await expect(page.getByRole('list', { name: '第三のクラスの評価用画像' }).getByAltText('green.png')).toBeVisible();
  await expect(page.getByRole('button', { name: model })).toHaveCount(0);
  await expect.poll(async () => (await storedDraft(page))?.imageHashes.length).toBe(9);
});

test('the narrow dock leads to the persistent conflict reason and the recovery controls', async ({ page, context }) => {
  await page.setViewportSize({ width: 320, height: 640 });
  await page.goto('./');
  await page.getByRole('button', { name: 'サンプルで試す' }).click();
  await expect.poll(async () => (await storedDraft(page))?.imageHashes.length).toBe(12);
  const other = await context.newPage();
  await other.goto('./');
  await expect(other.getByLabel('クラス1の名前')).toHaveValue('暖色');
  await other.getByLabel('クラス1の名前').fill('先に保存');
  await expect.poll(async () => (await storedDraft(page))?.labels[0]).toBe('先に保存');
  await page.getByLabel('クラス1の名前').fill('手元の編集');
  const stopped = page.getByRole('button', { name: '保存停止' });
  await expect(stopped).toBeVisible();
  await stopped.click();
  const reason = page.locator('.local-storage-status').getByRole('status').first();
  await expect(reason).toBeFocused();
  await expect(reason).toContainText(/別のタブ.*自動保存を停止.*バックアップ.*再読み込み/);
  expect(await fullyVisible(reason)).toBe(1);
  await page.getByLabel('クラス2の名前').fill('');
  await checkWidth(page);
  expect(await fullyVisible(page.locator('.dock-link'))).toBe(3);
  await stopped.click();
  expect(await fullyVisible(reason)).toBe(1);
  await page.getByLabel('クラス2の名前').fill('寒色');
  await download(page, 'プロジェクトをバックアップ');
  await expect(reason).toContainText('別のタブ');
  await page.reload();
  await expect(page.getByLabel('クラス1の名前')).toHaveValue('先に保存');
});

test.describe('touch controls on a narrow screen', () => {
  test.use({ hasTouch: true, isMobile: true, deviceScaleFactor: 2, viewport: { width: 320, height: 780 } });

  test('marks the last viewed image and reaches the project backup from the header', async ({ page }) => {
    await page.goto('./');
    await page.getByRole('button', { name: 'サンプルで試す' }).tap();
    const photos = page.locator('#dataset .thumbnail');
    await photos.first().tap();
    const viewer = page.getByRole('dialog', { name: '画像を拡大表示' });
    await viewer.getByRole('button', { name: '次の画像' }).tap();
    await expect(viewer.getByAltText('warm-2.png')).toBeVisible();
    await viewer.getByRole('button', { name: '拡大表示を閉じる' }).tap();
    await expect(photos.first()).toBeFocused();
    await expect(photos.nth(1)).toHaveAttribute('aria-current', 'true');
    await expect(page.locator('.thumbnail[aria-current="true"]')).toHaveCount(1);
    await page.getByRole('link', { name: '保存・復元' }).tap();
    await expect(page.locator('#storage')).toBeFocused();
    expect(await fullyVisible(page.getByRole('button', { name: 'プロジェクトをバックアップ' }))).toBe(1);
    await checkWidth(page);
  });
});
