import { test, expect, type Page } from '@playwright/test';
import { storedDraft } from './draft-storage';

const label = (page: Page) => page.getByLabel('クラス1の名前');
const status = (page: Page) => page.locator('.local-storage-status');
const demo = (page: Page) => page.getByRole('button', { name: 'サンプルで試す' });

async function ready(page: Page) {
  await page.clock.install();
  await page.goto('./');
  await expect(label(page)).toBeEnabled();
}

async function waitForLabel(page: Page, name: string) {
  await expect.poll(async () => (await storedDraft(page))?.labels[0]).toBe(name);
}

type TestWindow = Window & { holdingWrite?: boolean };

async function holdWriteOfB(page: Page) {
  // Extra reads delay a real commit without changing its contents.
  // Bound the hold even if an assertion fails before releaseWrite().
  await page.evaluate(() => {
    const put = IDBObjectStore.prototype.put;
    IDBObjectStore.prototype.put = function (...args) {
      const result = put.apply(this, args);
      if (this.name === 'drafts' && args[0]?.labels?.[0] === 'B') {
        IDBObjectStore.prototype.put = put;
        const w = window as TestWindow;
        w.holdingWrite = true;
        const deadline = performance.now() + 5_000;
        const keepOpen = () => {
          if (w.holdingWrite && performance.now() < deadline) this.get('current').onsuccess = keepOpen;
          else w.holdingWrite = false;
        };
        keepOpen();
      }
      return result;
    };
  });
  await label(page).fill('B');
  await page.waitForFunction(() => (window as TestWindow).holdingWrite, null, { timeout: 10_000 });
}

async function releaseWrite(page: Page) {
  const wasPending = await page.evaluate(() => {
    const w = window as TestWindow;
    const pending = w.holdingWrite;
    w.holdingWrite = false;
    return pending;
  });
  expect(wasPending).toBe(true);
}

test('undo during a pending IndexedDB write restores the final edit without resaving on reload', async ({ page }) => {
  await ready(page);
  await label(page).fill('A');
  await waitForLabel(page, 'A');
  const initial = await storedDraft(page);

  await holdWriteOfB(page);
  await label(page).fill('A');
  await expect(label(page)).toHaveValue('A');
  await releaseWrite(page);

  // Requiring two commits prevents the first A from satisfying the assertion.
  const expected = { ...initial, revision: initial!.revision + 2 };
  await expect.poll(() => storedDraft(page)).toEqual(expected);
  await expect(status(page)).toContainText('このブラウザに保存済み');
  await page.reload();
  await expect(label(page)).toHaveValue('A');
  await expect(status(page)).toContainText('前回の作業を復元');
  await page.clock.runFor(1_000); // beyond the 700 ms debounce
  expect(await storedDraft(page)).toEqual(expected);
});

test('undo before the debounce expires clears the pending status without another write', async ({ page }) => {
  await ready(page);
  await label(page).fill('A');
  await waitForLabel(page, 'A');
  const before = await storedDraft(page);
  await page.clock.pauseAt(new Date(await page.evaluate(() => Date.now() + 2_000)));
  await label(page).fill('B');
  await expect(status(page)).toContainText('自動保存を準備');
  await label(page).fill('A');
  await expect(status(page)).toContainText('このブラウザに保存済み');
  await page.clock.runFor(1_000);
  expect(await storedDraft(page)).toEqual(before);
});

test('an edit queued behind a conflicting write cannot hide the conflict or restart autosave', async ({ page, context }) => {
  await ready(page);
  await label(page).fill('A');
  await waitForLabel(page, 'A');
  const other = await context.newPage();
  await ready(other);
  await expect(label(other)).toHaveValue('A');
  await holdWriteOfB(page);
  await label(other).fill('first edit');
  await expect(status(other)).toContainText('ブラウザに保存しています');
  await label(other).fill('newer edit');
  await releaseWrite(page);
  await expect(status(other)).toContainText(/別のタブ.*自動保存を停止.*再読み込み/);
  await other.clock.runFor(1_000);
  await expect(label(other)).toHaveValue('newer edit');
  expect((await storedDraft(other))?.labels[0]).toBe('B');
  await other.reload();
  await expect(label(other)).toHaveValue('B');
});

test('a storage permission request keeps the autosave conflict and recovery steps visible', async ({ page, context }) => {
  await ready(page);
  await label(page).fill('first');
  await waitForLabel(page, 'first');
  const other = await context.newPage();
  // Exercise denial, an exception and a grant regardless of Chromium's policy.
  await other.addInitScript(() => {
    let attempts = 0;
    navigator.storage.persisted = async () => attempts >= 3;
    navigator.storage.persist = async () => {
      if (++attempts === 2) throw new Error('Persistence unavailable');
      return attempts >= 3;
    };
  });
  await ready(other);
  await expect(label(other)).toHaveValue('first');
  await label(page).fill('newer');
  await waitForLabel(page, 'newer');
  const newer = await storedDraft(page);
  await label(other).fill('unsaved');
  const conflict = /別のタブ.*自動保存を停止.*バックアップ.*再読み込み/;
  await expect(status(other)).toContainText(conflict);
  const persist = other.getByRole('button', { name: '保存保護をリクエスト' });
  for (const outcome of ['保存保護が許可されませんでした', '保存保護を設定できません', '保存保護を許可しました']) {
    await persist.click();
    await expect(status(other)).toContainText(outcome);
    await expect(status(other)).toContainText(conflict);
  }
  await label(other).fill('unsaved-again');
  await other.clock.runFor(1_000);
  await expect(status(other)).toContainText(conflict);
  expect(await storedDraft(other)).toEqual(newer);
  await other.reload();
  await expect(label(other)).toHaveValue('newer');
  await expect(status(other)).toContainText('前回の作業を復元');
});

test('a demo replaces a saved dataset only after explicit confirmation', async ({ page }) => {
  await ready(page);
  const png = await page.evaluate(() => {
    const canvas = document.createElement('canvas');
    canvas.width = 24;
    canvas.height = 16;
    canvas.getContext('2d')!.fillRect(3, 3, 6, 9);
    return canvas.toDataURL('image/png').split(',')[1];
  });
  await label(page).fill('検品用');
  await page.getByLabel('クラス1の学習用画像を追加').setInputFiles({
    name: 'inspection.png', mimeType: 'image/png', buffer: Buffer.from(png, 'base64'),
  });
  await page.locator('details.settings summary').click();
  const epochs = page.getByLabel('エポック数');
  const rate = page.getByLabel('学習率');
  await epochs.fill('27');
  await rate.fill('0.02');
  await expect.poll(() => storedDraft(page)).toMatchObject({
    labels: ['検品用', 'クラス2'], epochs: '27', learningRate: '0.02', imageHashes: [expect.stringMatching(/^[a-f0-9]{64}$/)],
  });
  const before = await storedDraft(page);
  let question = '';
  page.once('dialog', async dialog => {
    question = dialog.message();
    await dialog.dismiss();
  });
  await demo(page).click();
  expect(question).toMatch(/サンプル.*置き換え.*保存/);
  await page.clock.runFor(1_000);
  const checkProject = async () => {
    await expect(label(page)).toHaveValue('検品用');
    await expect(page.getByAltText('inspection.png')).toBeVisible();
    await expect(epochs).toHaveValue('27');
    await expect(rate).toHaveValue('0.02');
    expect(await storedDraft(page)).toEqual(before);
  };
  await checkProject();
  await page.reload();
  await expect(status(page)).toContainText('前回の作業を復元');
  await checkProject();

  page.once('dialog', dialog => dialog.accept());
  await demo(page).click();
  await expect(page.getByText('12 / 64 枚')).toBeVisible();
  await waitForLabel(page, '暖色');
  await page.reload();
  await expect(label(page)).toHaveValue('暖色');
  await expect(page.getByText('12 / 64 枚')).toBeVisible();
});

test('a class name alone is protected while the initial empty project needs no prompt', async ({ page }) => {
  await ready(page);
  const questions: string[] = [];
  page.on('dialog', async dialog => {
    questions.push(dialog.type());
    await dialog.dismiss();
  });
  await label(page).fill('検品用');
  await demo(page).click();
  expect(questions).toEqual(['confirm']);
  await expect(label(page)).toHaveValue('検品用');
  await label(page).fill('クラス1');
  await demo(page).click();
  await expect(page.getByText('12 / 64 枚')).toBeVisible();
  expect(questions).toEqual(['confirm']);
});
