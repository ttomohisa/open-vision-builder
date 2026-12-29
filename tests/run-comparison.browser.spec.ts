import { expect, test, type Page } from '@playwright/test';

const start = (page: Page) => page.getByRole('button', { name: '学習してONNXを作成' });
const evaluation = (page: Page) => page.getByRole('region', { name: '評価画像を確認' });
const comparison = (page: Page) => evaluation(page).getByRole('region', { name: '前回の学習と比較' });
const changes = (page: Page) => evaluation(page).getByRole('button', { name: /予測が変化/ });

async function train(page: Page) {
  await start(page).click();
  await expect(evaluation(page)).toBeVisible({ timeout: 150_000 });
}

async function square(page: Page, color: string, size: number, name: string) {
  const data = await page.evaluate(({ color, size }) => {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 112;
    const ctx = canvas.getContext('2d')!;
    ctx.fillStyle = color;
    ctx.fillRect((112 - size) / 2, (112 - size) / 2, size, size);
    return canvas.toDataURL().split(',')[1];
  }, { color, size });
  return { name, mimeType: 'image/png', buffer: Buffer.from(data, 'base64') };
}

test.beforeEach(async ({ page }) => {
  await page.goto('./');
  await page.getByRole('button', { name: 'サンプルで試す' }).click();
  await expect(page.getByText('12 / 64 枚')).toBeVisible();
});

test('training edits can swap two outcomes at the same total; filters use only the current images', async ({ page, context, baseURL }) => {
  const unexpected: string[] = [];
  context.on('request', request => {
    const url = new URL(request.url());
    if (url.protocol.startsWith('http') && (request.method() !== 'GET' || url.origin !== new URL(baseURL!).origin)) {
      unexpected.push(request.method() + ' ' + url.origin);
    }
  });
  page.on('websocket', () => unexpected.push('WebSocket'));
  page.on('pageerror', error => unexpected.push(error.message));
  const panel = evaluation(page);
  const matrix = panel.getByRole('table', { name: '混同行列' });
  const metrics = comparison(page).locator('dd');
  const extra = (colors: string[]) => Promise.all(colors.map((color, i) => square(page, color, 74 + 3 * i, 'extra-' + i + '.png')));
  await train(page);
  await expect(comparison(page)).toHaveCount(0);
  await expect(matrix.getByRole('cell')).toHaveText(['2', '0', '0', '2']);

  const first = await extra(['#504b93', '#534e99', '#4b60a4', '#55499a']);
  await page.getByLabel('クラス1の学習用画像を追加').setInputFiles(first);
  await expect(page.getByText('16 / 64 枚')).toBeVisible();
  await train(page);
  await expect(matrix.getByRole('cell')).toHaveText(['2', '0', '1', '1']);
  await expect(metrics).toHaveText(['4 / 4 枚', '3 / 4 枚', '0 枚', '1 枚']);
  await expect(panel.getByRole('listitem')).toContainText('cool-6.png');

  // Same evaluation set. Change only the training examples, in the other direction.
  for (const file of first) await page.getByRole('button', { name: file.name + 'を削除' }).click();
  await page.getByLabel('クラス2の学習用画像を追加').setInputFiles(await extra(['#bd5539', '#c65048', '#b5574a', '#c55949']));
  await expect(page.getByText('16 / 64 枚')).toBeVisible();
  await train(page);
  await expect(matrix.getByRole('cell')).toHaveText(['1', '1', '0', '2']);
  await expect(metrics).toHaveText(['3 / 4 枚', '3 / 4 枚', '1 枚', '1 枚']);
  await expect(changes(page)).toContainText('2');
  await changes(page).press('Enter');
  await expect(panel.locator('.evaluation-file span')).toHaveText(['warm-6.png', 'cool-6.png']);
  await expect(panel.locator('.previous-prediction')).toHaveText(['前回の予測 暖色（正解）', '前回の予測 暖色（誤り）']);
  await panel.screenshot({ path: 'artifacts/browser/comparison-swap.png' });
  await page.setViewportSize({ width: 320, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(320);
  await panel.screenshot({ path: 'artifacts/browser/comparison-narrow.png' });
  await matrix.getByRole('button', { name: '正解 暖色、予測 寒色、1枚' }).click();
  await expect(changes(page)).toHaveAttribute('aria-pressed', 'false');
  await expect(panel.getByRole('listitem')).toContainText('warm-6.png');
  await panel.getByRole('button', { name: /すべて/ }).click();
  await expect(panel.getByRole('listitem')).toHaveCount(4);
  await expect(metrics).toHaveText(['3 / 4 枚', '3 / 4 枚', '1 枚', '1 枚']);
  expect(unexpected).toEqual([]);
});

test('a corrected evaluation label is not a gain, and the next successful run becomes the baseline', async ({ page }) => {
  const file = await square(page, '#2764c7', 80, 'warm-5.png');
  await page.getByLabel('クラス1の評価用画像を追加').setInputFiles(file);
  await expect(page.getByText('13 / 64 枚')).toBeVisible();
  await train(page);
  await expect(page.locator('.accuracy-metric p')).toHaveText('4 / 5枚が正解');
  await page.getByLabel('判定する画像を選択').setInputFiles(file);
  await expect(page.locator('.try-prediction')).toContainText('寒色', { timeout: 30_000 });
  const panel = evaluation(page);
  const cell = panel.getByRole('button', { name: '正解 暖色、予測 寒色、1枚' });
  await cell.click();
  const edit = panel.getByRole('button', { name: '評価画像5の正解ラベルを訂正' });
  const dialog = page.getByRole('dialog');
  await edit.click();
  await page.keyboard.press('Escape');
  await expect(cell).toHaveAttribute('aria-pressed', 'true');
  await edit.click();
  await dialog.getByRole('radio', { name: '寒色' }).check();
  await dialog.getByRole('button', { name: '訂正を確定' }).click();
  const note = page.locator('.comparison-note');
  await expect(note).toContainText('正解ラベルが変わりました');
  await expect(page.getByLabel('判定する画像を選択')).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'モデル一式をダウンロード' })).toHaveCount(0);
  await train(page);
  await expect(page.locator('.accuracy-metric p')).toHaveText('5 / 5枚が正解');
  await expect(note).toContainText('正解ラベルが変わりました');
  await expect(comparison(page)).toHaveCount(0);
  await expect(changes(page)).toHaveCount(0);
  await panel.screenshot({ path: 'artifacts/browser/comparison-corrected.png' });

  await page.locator('details.settings summary').click();
  await page.getByLabel('エポック数').fill('39');
  await train(page);
  await expect(note).toHaveCount(0);
  await expect(comparison(page).locator('dd')).toHaveText(['5 / 5 枚', '5 / 5 枚', '0 枚', '0 枚']);
  await expect(changes(page)).toBeDisabled();
});

test('cancelled edits and failed or stopped jobs keep the baseline; replacements and reload clear it', async ({ page, context }) => {
  await train(page);
  const download = page.waitForEvent('download');
  await page.getByRole('button', { name: 'プロジェクトをバックアップ' }).click();
  const zip = await (await download).path();
  const restore = page.getByLabel('プロジェクトZIPを選択');
  const sample = page.getByRole('button', { name: 'サンプルで試す' });
  page.once('dialog', dialog => dialog.dismiss());
  await sample.click();
  page.once('dialog', dialog => dialog.dismiss());
  await restore.setInputFiles(zip!);
  await expect(start(page)).toBeEnabled();
  await expect(evaluation(page)).toBeVisible();

  await context.route('**/mobilenetv4-small/model.json', route => route.abort(), { times: 1 });
  await start(page).click();
  await expect(page.locator('#training').getByRole('alert')).toBeVisible();
  await start(page).click();
  await page.getByRole('button', { name: '中断' }).click();
  await expect(page.getByText('学習を中断しました。')).toBeVisible();
  await train(page);
  await expect(comparison(page).locator('dd')).toHaveText(['4 / 4 枚', '4 / 4 枚', '0 枚', '0 枚']);

  // The ZIP even has the same evaluation IDs and bytes.
  page.once('dialog', dialog => dialog.accept());
  await restore.setInputFiles(zip!);
  await expect(page.getByText(/プロジェクトを復元しました/)).toBeVisible();
  await train(page);
  await expect(page.locator('.run-comparison, .comparison-note')).toHaveCount(0);
  page.once('dialog', dialog => dialog.accept());
  await sample.click();
  await expect(page.getByText(/サンプルを用意しました/)).toBeVisible();
  await train(page);
  await expect(page.locator('.run-comparison, .comparison-note')).toHaveCount(0);
  await expect(page.locator('.local-storage-status')).toContainText('保存済み');
  await page.reload();
  await expect(page.getByText('12 / 64 枚')).toBeVisible();
  await train(page);
  await expect(page.locator('.run-comparison, .comparison-note')).toHaveCount(0);
});
