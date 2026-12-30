import { expect, test, type Locator, type Page } from '@playwright/test';

async function dropImages(target: Locator, names: string[]) {
  const dataTransfer = await target.page().evaluateHandle(async names => {
    const transfer = new DataTransfer();
    for (const [i, name] of names.entries()) {
      const canvas = document.createElement('canvas');
      canvas.width = i ? 50 : 180;
      canvas.height = i ? 140 : 60;
      const context = canvas.getContext('2d')!;
      context.fillStyle = i ? '#935224' : '#4876ab';
      context.fillRect(0, 0, canvas.width, canvas.height);
      const png = await new Promise<Blob>(resolve => canvas.toBlob(blob => resolve(blob!)));
      transfer.items.add(new File([name === 'bad.png' ? 'invalid' : png], name, { type: 'image/png' }));
    }
    return transfer;
  }, names);
  try {
    await target.dispatchEvent('dragover', { dataTransfer });
    await target.dispatchEvent('drop', { dataTransfer });
  } finally {
    await dataTransfer.dispose();
  }
}

const train = (page: Page) => page.getByRole('button', { name: '学習してONNXを作成' });

test('edits the class directly, adds a batch and browses the original images with the keyboard', async ({ page }) => {
  await page.goto('./');
  await page.getByLabel('クラス1の名前').fill('縦と横');
  const row = page.locator('.class-card').first();
  await dropImages(row.locator('.train'), ['wide.png', 'tall.png']);
  const list = row.getByRole('list', { name: '縦と横の学習用画像' });
  await expect(list.locator('img')).toHaveCount(2);
  await expect(row.locator('.test img')).toHaveCount(0);
  const opener = list.getByRole('button', { name: /wide.pngを拡大/ });
  await opener.press('Enter');
  const dialog = page.getByRole('dialog', { name: '画像を拡大表示' });
  await expect(dialog).toContainText('縦と横');
  await expect(dialog.locator('img')).toHaveAttribute('src', await list.getByAltText('wide.png').getAttribute('src') as string);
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
