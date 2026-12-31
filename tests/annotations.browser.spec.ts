import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { test as base, expect, type Locator, type Page } from '@playwright/test';
import { startEditor } from './annotations-preview';
import { storedDraft } from './draft-storage';

let server: Awaited<ReturnType<typeof startEditor>>;
const test = base.extend({
  page: async ({ page }, use) => withEditor(page, use),
});

async function withEditor(page: Page, use: (page: Page) => Promise<void>, classificationURL?: string) {
  const context = page.context();
  const root = new URL('/', classificationURL ?? server.resolvedUrls!.local[0]);
  if (classificationURL) {
    await page.goto(classificationURL);
    await page.getByRole('button', { name: 'サンプルで試す' }).click();
    await expect.poll(async () => (await storedDraft(page))?.imageHashes.length).toBe(12);
  }
  const before = classificationURL ? await storedDraft(page) : null;
  const problems: string[] = [];
  let loaded = false;
  await context.route('**/*', async route => {
    const request = route.request();
    const url = new URL(request.url());
    if (!loaded && url.origin === root.origin && !url.search && request.method() === 'GET'
      && !request.postData() && (url.pathname === '/' || /^\/assets\/index-[\w-]+\.(js|css)$/.test(url.pathname))) {
      // Serve the actual editor build at the classification origin so it shares the same IndexedDB.
      if (classificationURL) {
        return route.fulfill({ path: server.config.build.outDir + (url.pathname === '/' ? '/index.html' : url.pathname) });
      }
      return route.continue();
    }
    problems.push('Unexpected request: ' + request.method());
    await route.abort();
  });
  await context.routeWebSocket('**/*', socket => { problems.push('WebSocket'); return socket.close(); });
  page.on('pageerror', error => problems.push(error.message));
  await page.goto(root.href);
  loaded = true;
  await use(page);
  expect(await page.evaluate(async () => [localStorage.length, sessionStorage.length, (await indexedDB.databases()).length]))
    .toEqual([0, 0, classificationURL ? 1 : 0]);
  if (classificationURL) {
    expect(await storedDraft(page)).toEqual(before);
    await page.goto('about:blank');
    await context.unrouteAll();
    await page.goto(classificationURL);
    await expect(page.getByText('12 / 64 枚')).toBeVisible();
    expect(await storedDraft(page)).toEqual(before);
  }
  expect(problems).toEqual([]);
}

test.use({ viewport: { width: 1366, height: 900 }, serviceWorkers: 'block', trace: 'off' });
test.beforeAll(async () => { server = await startEditor(); });
test.afterAll(async () => { await server?.close(); });

const button = (page: Page, name: string) => page.getByRole('button', { name, exact: true });
const thumb = (page: Page, index: number) => page.getByRole('button', { name: new RegExp('^画像' + index + ' ') });
const stage = (page: Page) => page.getByRole('group', { name: '画像上の枠' });
const image = (page: Page) => stage(page).getByRole('img');
const boxes = (page: Page) => stage(page).locator('[data-box]');
const output = (page: Page) => page.getByLabel('元画像の左上と右下');

async function addClass(page: Page, name: string) {
  await page.getByLabel('クラス名', { exact: true }).fill(name);
  await button(page, '追加').click();
}

async function sample(page: Page) {
  await button(page, '生成サンプルを試す').click();
  await expect(image(page)).toBeVisible();
  await addClass(page, '果物');
}

async function generated(page: Page, rotate = false, color = 'red') {
  const mimeType = rotate ? 'image/jpeg' : 'image/png';
  const data = await page.evaluate(({ type, color }) => {
    const canvas = document.createElement('canvas');
    canvas.width = 400;
    canvas.height = 240;
    const ctx = canvas.getContext('2d')!;
    ctx.fillStyle = 'white';
    ctx.fillRect(0, 0, 400, 240);
    ctx.fillStyle = color;
    ctx.fillRect(50, 30, 250, 150);
    return canvas.toDataURL(type, 1).split(',')[1];
  }, { type: mimeType, color });
  let buffer = Buffer.from(data, 'base64');
  if (rotate) {
    // APP1 EXIF orientation 6. Clockwise rotation maps (x,y) to (240-y,x).
    const orientation = Buffer.from('ffe100224578696600004d4d002a00000008000101120003000000010006000000000000', 'hex');
    buffer = Buffer.concat([buffer.subarray(0, 2), orientation, buffer.subarray(2)]);
  }
  return { name: rotate ? 'portrait.jpg' : 'landscape.png', mimeType, buffer };
}

type Point = { x: number; y: number };
type Edges = [number, number, number, number];
async function frame(locator: Locator) {
  await expect(locator).toBeVisible();
  const rect = (await locator.boundingBox())!;
  return (x: number, y: number): Point => ({ x: rect.x + x * rect.width, y: rect.y + y * rect.height });
}

async function drag(page: Page, start: Point, end: Point) {
  await page.mouse.move(start.x, start.y);
  await page.mouse.down();
  await page.mouse.move(end.x, end.y, { steps: 4 });
  await page.mouse.up();
}

async function touchDrag(page: Page, start: Point, end: Point, { cancel, lift }: {
  cancel?: boolean; lift?: number;
} = {}) {
  const session = await page.context().newCDPSession(page);
  // Stop at the corner before lifting. A one-frame fling suppresses the next tap in Chromium.
  await session.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [start], timestamp: lift && lift - .35 });
  await session.send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: [end], timestamp: lift && lift - .14 });
  await session.send('Input.dispatchTouchEvent', { type: cancel ? 'touchCancel' : 'touchEnd', touchPoints: [], timestamp: lift });
  await session.detach();
}

// Measure both the visible overlay (independently of the editor's conversion)
// and its coordinate readout, in oriented source pixels. Limit each edge to 2 px.
async function checkBox(page: Page, expected: Edges) {
  await expect(output(page)).toBeVisible();
  const drawn = await stage(page).evaluate(view => {
    const img = view.querySelector('img')!;
    const area = img.getBoundingClientRect();
    const box = view.querySelector('[data-active=true]')!.getBoundingClientRect();
    const x = (n: number) => (n - area.x) * img.naturalWidth / area.width;
    const y = (n: number) => (n - area.y) * img.naturalHeight / area.height;
    return [x(box.left), y(box.top), x(box.right), y(box.bottom)];
  });
  const values = (await output(page).innerText()).replace(' px', '').split(', ').map(Number);
  expect(values).toHaveLength(4);
  const error = Math.max(...[drawn, values].flatMap(edges => edges.map((n, i) => Math.abs(n - expected[i]))));
  expect(error).toBeLessThanOrEqual(2);
  return error;
}

for (const touch of [false, true]) {
  test.describe(touch ? 'touch' : 'mouse', () => {
    if (touch) test.use({ hasTouch: true, isMobile: true, deviceScaleFactor: 2, viewport: { width: 390, height: 844 } });

    test('matches known edges after reverse drag and two-point EXIF drawing', async ({ page }) => {
      await page.getByLabel('追加する画像').setInputFiles([await generated(page), await generated(page, true)]);
      await expect(image(page)).toBeVisible();
      await addClass(page, '赤い板');
      await stage(page).scrollIntoViewIfNeeded();
      const at = await frame(image(page));
      const start = at(300 / 400, 180 / 240), end = at(50 / 400, 30 / 240);
      if (touch) {
        await touchDrag(page, start, end, { cancel: true });
        await expect(boxes(page)).toHaveCount(0);
        await touchDrag(page, start, end);
      } else {
        await drag(page, at(-0.01, 0.5), start);
        await drag(page, at(0.1, 0.5), at(0.7, 0.5));
        await expect(page.getByText(/幅と高さ/)).toBeVisible();
        await expect(boxes(page)).toHaveCount(0);
        await drag(page, start, end);
      }
      const landscape = await checkBox(page, [50, 30, 300, 180]);
      await thumb(page, 2).click();
      await expect(image(page)).toHaveAttribute('alt', 'portrait.jpg');
      await stage(page).scrollIntoViewIfNeeded();
      const portrait = await frame(image(page));
      expect(await image(page).evaluate((img: HTMLImageElement) => {
        const canvas = document.createElement('canvas');
        canvas.width = img.naturalWidth;
        canvas.height = img.naturalHeight;
        const ctx = canvas.getContext('2d')!;
        ctx.drawImage(img, 0, 0);
        return [canvas.width, canvas.height, ctx.getImageData(200, 70, 1, 1).data[1] < 20,
          ctx.getImageData(40, 70, 1, 1).data[1] > 240];
      })).toEqual([240, 400, true, true]);
      const tap = ({ x, y }: Point) => touch ? page.touchscreen.tap(x, y) : page.mouse.click(x, y);
      await tap(portrait(60 / 240, 50 / 400));
      await expect(button(page, '描画を中止')).toBeVisible();
      await tap(portrait(210 / 240, 300 / 400));
      const rotated = await checkBox(page, [60, 50, 210, 300]);
      console.log('Max edge error (source px), landscape / EXIF 6:', landscape.toFixed(3), rotated.toFixed(3));
      await button(page, '選択・移動').click();
      await stage(page).scrollIntoViewIfNeeded();
      const handle = (await frame(page.locator('[data-corner=se]')))(0.5, 0.5);
      const outside = (await frame(image(page)))(1.05, 1.04);
      await (touch ? touchDrag : drag)(page, handle, outside);
      await checkBox(page, [60, 50, 240, 400]);
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
    });

    test('a 14 × 12 CSS px box still has four separate handles and a draggable center', async ({ page }) => {
      await sample(page);
      await stage(page).scrollIntoViewIfNeeded();
      const from = (await frame(image(page)))(0.4, 0.5);
      const move = touch ? touchDrag : drag;
      await move(page, from, { x: from.x + 14, y: from.y + 12 });
      await button(page, '選択・移動').click();
      await stage(page).scrollIntoViewIfNeeded();
      const box = boxes(page);
      await expect(box).toHaveCount(1);
      expect(await box.evaluate(el => {
        const r = el.getBoundingClientRect();
        return [[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 0.5]].map(([x, y]) => {
          const hit = document.elementFromPoint(r.left + x * r.width, r.top + y * r.height);
          return hit === el ? 'body' : hit?.getAttribute('data-corner');
        });
      })).toEqual(['nw', 'ne', 'sw', 'se', 'body']);
      const start = (await frame(box))(0.5, 0.5);
      await move(page, start, { x: start.x + 30, y: start.y + 20 });
      const after = (await box.boundingBox())!;
      expect(after.width).toBeCloseTo(14, 0);
      expect(after.height).toBeCloseTo(12, 0);
      expect(after.x + after.width / 2 - start.x).toBeCloseTo(30, 0);
      expect(after.y + after.height / 2 - start.y).toBeCloseTo(20, 0);
    });
  });
}

test('zoom and pan preserve the frame; moving and resizing all four corners use source coordinates', async ({ page }) => {
  await sample(page);
  const before = await frame(image(page));
  const pin = before(0.3, 0.2);
  await page.mouse.click(pin.x, pin.y);
  await expect(button(page, '描画を中止')).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(button(page, '描画を中止')).toHaveCount(0);
  await expect(button(page, '元に戻す')).toBeDisabled();
  await button(page, '拡大').click();
  await button(page, '拡大').click();
  await button(page, '表示移動').click();
  const center = (await frame(stage(page)))(0.5, 0.5);
  const zoomed = await frame(image(page));
  expect(zoomed(1, 0).x - zoomed(0, 0).x).toBeCloseTo((before(1, 0).x - before(0, 0).x) * 1.5, 1);
  await drag(page, center, { x: center.x + 32, y: center.y + 20 });
  const at = await frame(image(page));
  expect(at(0, 0).x - zoomed(0, 0).x).toBeCloseTo(32, 0);
  await button(page, '囲む').click();
  await drag(page, at(0.3, 0.3), at(0.7, 0.7));
  await checkBox(page, [240, 144, 560, 336]);
  await button(page, '選択・移動').click();
  await button(page, '対象ありで確認').click();
  const corners: [string, number, number, Edges][] = [
    ['nw', 0.25, 0.25, [200, 120, 560, 336]],
    ['ne', 0.75, 0.2, [200, 96, 600, 336]],
    ['sw', 0.2, 0.75, [160, 96, 600, 360]],
    ['se', 0.8, 0.8, [160, 96, 640, 384]],
  ];
  for (const [corner, x, y, expected] of corners) {
    const grip = await frame(page.locator('[data-corner=' + corner + ']'));
    await drag(page, grip(0.5, 0.5), at(x, y));
    await checkBox(page, expected);
    await expect(thumb(page, 1)).toHaveAccessibleName(/未確認 枠1個/);
  }
  await button(page, '全体を表示').click();
  await checkBox(page, [160, 96, 640, 384]);
  const fitted = await frame(image(page));
  await drag(page, fitted(0.5, 0.5), fitted(-0.07, -0.1));
  await checkBox(page, [0, 0, 480, 288]);
  await page.keyboard.press('Control+z');
  await button(page, '1 果物').click();
  await checkBox(page, [160, 96, 640, 384]);
  await page.keyboard.press('Control+Shift+z');
  await button(page, '1 果物').click();
  await checkBox(page, [0, 0, 480, 288]);
});

test('scrolling mid-drag keeps drawing, moving and resizing aligned with the image', async ({ page }) => {
  await sample(page);
  for (let i = 0; i < 4; i++) await button(page, '拡大').click();

  async function dragWhileScrolling(start: Point, scroll: Point, end: Point) {
    const before = await frame(image(page));
    const target = before(end.x, end.y);
    await page.mouse.move(start.x, start.y);
    await page.mouse.down();
    await page.mouse.move(target.x - scroll.x, target.y - scroll.y);
    // Release without a further pointermove. The image moved under the pointer.
    await stage(page).evaluate((view, delta) => view.scrollBy(delta.x, delta.y), scroll);
    const after = await frame(image(page));
    expect(before(0, 0).x - after(0, 0).x).toBeCloseTo(scroll.x, 0);
    expect(before(0, 0).y - after(0, 0).y).toBeCloseTo(scroll.y, 0);
    await page.mouse.up();
  }

  const from = (await frame(image(page)))(0.4, 0.4);
  await dragWhileScrolling(from, { x: 80, y: 95 }, { x: 0.6, y: 0.6 });
  await checkBox(page, [320, 192, 480, 288]);
  await button(page, '選択・移動').click();
  const center = (await frame(image(page)))(0.5, 0.5);
  await dragWhileScrolling(center, { x: -80, y: -95 }, { x: 0.55, y: 0.55 });
  await checkBox(page, [360, 216, 520, 312]);
  const corners: [string, number, Point, Edges][] = [
    ['nw', 1, { x: 0.4, y: 0.4 }, [320, 192, 520, 312]],
    ['ne', -1, { x: 0.7, y: 0.35 }, [320, 168, 560, 312]],
    ['sw', 1, { x: 0.35, y: 0.7 }, [280, 168, 560, 336]],
    ['se', -1, { x: 0.75, y: 0.75 }, [280, 168, 600, 360]],
  ];
  for (const [corner, direction, end, expected] of corners) {
    const grip = (await frame(page.locator('[data-corner=' + corner + ']')))(0.5, 0.5);
    await dragWhileScrolling(grip, { x: 80 * direction, y: 95 * direction }, end);
    await checkBox(page, expected);
  }
});

test('overlap list, stable IDs, label corrections, rename, delete and image-local undo', async ({ page }) => {
  await sample(page);
  await addClass(page, '葉');
  await page.getByLabel('囲むクラス').selectOption({ label: '果物' });
  const at = await frame(image(page));
  await drag(page, at(0.1, 0.2), at(0.6, 0.7));
  await drag(page, at(0.1, 0.2), at(0.6, 0.7));
  await expect(boxes(page)).toHaveCount(2);
  const ids = await boxes(page).evaluateAll(nodes => nodes.map(node => node.getAttribute('data-box')));
  expect(new Set(ids).size).toBe(2);
  await button(page, '対象ありで確認').click();
  await button(page, '1 果物').click();
  await expect(boxes(page).first()).toHaveAttribute('data-active', 'true');
  await page.getByLabel('枠 1 のクラス').selectOption({ label: '葉' });
  await expect(thumb(page, 1)).toHaveAccessibleName(/未確認 枠2個/);
  await button(page, '対象ありで確認').click();
  await button(page, '葉を改名').click();
  await page.getByLabel('新しい表示名').fill('青葉');
  await button(page, '保存').click();
  await expect(button(page, '1 青葉')).toHaveAttribute('aria-pressed', 'true');
  await expect(thumb(page, 1)).toHaveAccessibleName(/対象あり確認済み/);
  await button(page, '枠を削除').click();
  await expect(boxes(page)).toHaveAttribute('data-box', ids[1]!);
  await expect(thumb(page, 1)).toHaveAccessibleName(/未確認 枠1個/);
  await thumb(page, 2).click();
  await expect(boxes(page)).toHaveCount(0);
  await expect(button(page, '元に戻す')).toBeDisabled();
  const portrait = await frame(image(page));
  await drag(page, portrait(0.2, 0.1), portrait(0.8, 0.4));
  await button(page, '枠を削除').click();
  await expect(thumb(page, 2)).toHaveAccessibleName(/未確認 枠0個/);
  await thumb(page, 1).click();
  await button(page, '元に戻す').click();
  await expect(boxes(page).first()).toHaveAttribute('data-box', ids[0]!);
  await expect(button(page, '1 青葉')).toBeVisible();
  await thumb(page, 2).click();
  await expect(button(page, 'やり直す')).toBeDisabled();
  await button(page, '元に戻す').click();
  await expect(boxes(page)).toHaveCount(1);
  await thumb(page, 1).click();
  await button(page, 'やり直す').click();
  await expect(boxes(page)).toHaveAttribute('data-box', ids[1]!);
});

async function decide(page: Page, accept: boolean, scope: RegExp, operation: () => Promise<void>) {
  const [message] = await Promise.all([
    page.waitForEvent('dialog').then(async dialog => {
      await (accept ? dialog.accept() : dialog.dismiss());
      return dialog.message();
    }),
    operation(),
  ]);
  expect(message).toMatch(scope);
}

test('explicit negatives and confirmation before adding a box or changing target classes', async ({ page }) => {
  await sample(page);
  const at = await frame(image(page));
  await drag(page, at(0.1, 0.1), at(0.4, 0.7));
  await button(page, '対象ありで確認').click();
  await thumb(page, 3).click();
  await button(page, '対象なしで確認').click();
  await expect(thumb(page, 3)).toHaveAccessibleName(/対象なし確認済み/);
  const background = await frame(image(page));
  const draw = () => drag(page, background(0.3, 0.3), background(0.8, 0.8));
  await decide(page, false, /この画像だけ未確認/, draw);
  await expect(thumb(page, 3)).toHaveAccessibleName(/対象なし確認済み 枠0個/);
  await decide(page, true, /この画像だけ未確認/, draw);
  await expect(thumb(page, 3)).toHaveAccessibleName(/未確認 枠1個/);
  await button(page, '元に戻す').click();
  await expect(thumb(page, 3)).toHaveAccessibleName(/未確認 枠0個/);
  await button(page, '対象なしで確認').click();
  await addClass(page, ' 果物 ');
  await expect(page.getByRole('alert')).toContainText('同じ名前');
  await decide(page, false, /確認済み2枚（対象なし1枚/, () => addClass(page, '葉'));
  await expect(page.getByRole('alert')).toHaveCount(0);
  await expect(button(page, '葉を削除')).toHaveCount(0);
  await expect(thumb(page, 1)).toHaveAccessibleName(/対象あり確認済み/);
  await expect(thumb(page, 3)).toHaveAccessibleName(/対象なし確認済み/);
  await decide(page, true, /確認済み2枚（対象なし1枚/, () => addClass(page, '葉'));
  await expect(thumb(page, 1)).toHaveAccessibleName(/未確認 枠1個/);
  await expect(thumb(page, 3)).toHaveAccessibleName(/未確認 枠0個/);
  await thumb(page, 1).click();
  await button(page, '対象ありで確認').click();
  const remove = () => button(page, '果物を削除').click();
  await decide(page, false, /1枚から1個.*1枚を未確認/, remove);
  await expect(thumb(page, 1)).toHaveAccessibleName(/対象あり確認済み 枠1個/);
  await expect(button(page, '元に戻す')).toBeEnabled();
  await decide(page, true, /2枚の枠の操作履歴/, remove);
  await expect(thumb(page, 1)).toHaveAccessibleName(/未確認 枠0個/);
  await expect(button(page, '元に戻す')).toBeDisabled();
  await thumb(page, 3).click();
  await expect(button(page, 'やり直す')).toBeDisabled();
});

test('an invalid batch or canceled same-name replacement never erases current work', async ({ page }) => {
  const original = { ...await generated(page), name: 'same' };
  const replacement = { ...await generated(page, true), name: 'same' };
  const other = { ...await generated(page, true, 'blue'), name: 'same' };
  const corrupt = { ...original, name: 'broken.png', buffer: Buffer.from([1, 2, 3]) };
  const add = page.getByLabel('追加する画像');
  const replace = page.getByLabel('置き換える画像');
  await add.setInputFiles([original, other]);
  await expect(image(page)).toBeVisible();
  await addClass(page, '赤い板');
  const at = await frame(image(page));
  await drag(page, at(0.1, 0.1), at(0.8, 0.7));
  await button(page, '対象ありで確認').click();
  const id = await boxes(page).getAttribute('data-box');
  await add.setInputFiles([original, corrupt]);
  await expect(page.getByRole('alert')).toContainText('broken.png');
  await expect(thumb(page, 3)).toHaveCount(0);
  await button(page, '閉じる').click();
  await add.setInputFiles([{ ...original, name: 'renamed.png' }]);
  await expect(page.getByRole('alert')).toContainText('同じ内容');
  await expect(thumb(page, 3)).toHaveCount(0);
  await replace.setInputFiles(other);
  await expect(page.getByRole('alert')).toContainText('同じ内容');
  await expect(boxes(page)).toHaveAttribute('data-box', id!);
  await replace.setInputFiles(corrupt);
  await expect(page.getByRole('alert')).toContainText('broken.png');
  await decide(page, false, /この1枚の枠1個.*操作履歴/, () => replace.setInputFiles(replacement));
  await expect(thumb(page, 1)).toHaveAccessibleName(/対象あり確認済み 枠1個/);
  await expect(boxes(page)).toHaveAttribute('data-box', id!);
  await expect(button(page, '元に戻す')).toBeEnabled();
  await thumb(page, 2).click();
  await expect(boxes(page)).toHaveCount(0);
  await expect(button(page, '元に戻す')).toBeDisabled();
  const portrait = await frame(image(page));
  await drag(page, portrait(0.2, 0.2), portrait(0.7, 0.8));
  await thumb(page, 1).click();
  await expect(boxes(page)).toHaveAttribute('data-box', id!);
  await decide(page, true, /同名でも枠は引き継ぎません/, () => replace.setInputFiles(replacement));
  await expect(page.getByText('240 × 400')).toBeVisible();
  await expect(thumb(page, 1)).toHaveAccessibleName(/未確認 枠0個/);
  await expect(button(page, '元に戻す')).toBeDisabled();
  await expect(thumb(page, 2)).toHaveAccessibleName(/未確認 枠1個/);
});

const dialog = (page: Page) => page.getByRole('dialog', { name: '注釈を復元' });
const jsonInput = (page: Page) => dialog(page).getByLabel('注釈JSON', { exact: true });
const originals = (page: Page) => dialog(page).getByLabel('復元用の元画像');
const apply = (page: Page) => button(page, '置き換えて復元');

async function downloadAnnotations(page: Page) {
  const pending = page.waitForEvent('download');
  await button(page, '注釈を保存').click();
  const download = await pending;
  expect(download.suggestedFilename()).toBe('open-vision-annotations.json');
  return { name: download.suggestedFilename(), mimeType: 'application/json', buffer: await readFile(await download.path()) };
}

const targetDialog = (page: Page) => page.getByRole('dialog', { name: '学習入力の確認' });
const received = (page: Page) => targetDialog(page).getByRole('list', { name: '学習用の正解' }).getByRole('listitem');

async function checkTargets(page: Page, expected: {
  id: string; name: string; boxes: [label: string, cx: number, cy: number, width: number, height: number][];
}[]) {
  await expect(button(page, '学習入力を確認')).toBeEnabled();
  await button(page, '学習入力を確認').click();
  const rows = received(page);
  await expect(rows).toHaveCount(expected.length);
  for (const [i, { id, name, boxes }] of expected.entries()) {
    const row = rows.nth(i);
    await expect(row).toHaveAttribute('data-image-id', id);
    await expect(row.locator('strong')).toHaveText(name);
    await expect(row).toContainText(`${boxes.length}枠`);
    await expect(row.locator('dt')).toHaveText(boxes.map(([label]) => label));
    const coords = await row.locator('dd').allTextContents();
    expect(coords).toHaveLength(boxes.length);
    coords.forEach((text, j) => {
      const [, ...expectedBox] = boxes[j];
      const values = text.split(', ').map(Number);
      expect(values).toHaveLength(4);
      values.forEach((value, k) => expect(value).toBeCloseTo(expectedBox[k], 2));
    });
  }
  await targetDialog(page).getByRole('button', { name: '閉じる' }).click();
  await expect(targetDialog(page)).toHaveCount(0);
  await expect(button(page, '学習入力を確認')).toBeFocused();
}

test('handoff distinguishes no reviewed images from a negative and preserves larger class lists', async ({ page }) => {
  async function unavailable(reason: string) {
    await button(page, '学習入力を確認').click();
    await expect(targetDialog(page)).toContainText(reason);
    await expect(received(page)).toHaveCount(0);
    await page.keyboard.press('Escape');
    await expect(targetDialog(page)).toHaveCount(0);
  }

  await unavailable('クラスを作成');
  await addClass(page, '果物');
  await unavailable('画像を追加');
  await button(page, '生成サンプルを試す').click();
  await expect(image(page)).toBeVisible();
  await unavailable('対象なしで確認');
  await thumb(page, 3).click();
  await button(page, '対象なしで確認').click();
  const saved = JSON.parse((await downloadAnnotations(page)).buffer.toString());
  await checkTargets(page, [{ id: saved.images[2].id, name: '背景.png', boxes: [] }]);
  await decide(page, true, /確認済み1枚/, () => addClass(page, '葉'));
  await addClass(page, '枝');
  await button(page, '対象なしで確認').click();
  const before = await downloadAnnotations(page);
  await unavailable('1〜2クラス');
  expect((await downloadAnnotations(page)).buffer.equals(before.buffer)).toBe(true);
});

test('annotation JSON restores reversed originals in a fresh context and hands off only reviewed targets', async ({ page, browser, baseURL }) => {
  expect(baseURL).toBeTruthy();
  const files = [await generated(page, true), await generated(page), await generated(page, false, 'green')]
    .map(file => ({ ...file, name: 'same-name' }));
  await page.getByLabel('追加する画像').setInputFiles(files);
  await expect(image(page)).toBeVisible();
  await addClass(page, '赤い板');
  await addClass(page, '緑の板');
  await page.getByLabel('囲むクラス').selectOption({ label: '赤い板' });
  const at = await frame(image(page));
  await drag(page, at(0.1, 0.1), at(0.45, 0.3));
  await drag(page, at(0.5, 0.6), at(0.9, 0.9));
  const ids = await boxes(page).evaluateAll(nodes => nodes.map(n => n.getAttribute('data-box')));
  expect(ids).toHaveLength(2);
  await button(page, '対象ありで確認').click();
  await thumb(page, 2).click();
  await button(page, '対象なしで確認').click();
  await thumb(page, 3).click();
  await page.getByLabel('囲むクラス').selectOption({ label: '緑の板' });
  const landscape = await frame(image(page));
  await drag(page, landscape(0.125, 0.125), landscape(0.75, 0.75));

  const saved = await downloadAnnotations(page);
  const data = JSON.parse(saved.buffer.toString());
  expect(saved.buffer.toString()).not.toContain('same-name');
  expect(data.images).toMatchObject([
    { width: 240, height: 400, review: 'complete', boxes: ids.map(id => ({ id, classId: data.classes[0].id })) },
    { width: 400, height: 240, review: 'empty', boxes: [] },
    { review: 'unreviewed', boxes: [{ classId: data.classes[1].id }] },
  ]);
  files.forEach((file, i) => expect(data.images[i].sha256).toBe(createHash('sha256').update(file.buffer).digest('hex')));

  const fresh = await browser.newContext({ serviceWorkers: 'block', viewport: { width: 1366, height: 900 } });
  try {
    await withEditor(await fresh.newPage(), async other => {
      await button(other, '注釈を復元').click();
      await jsonInput(other).setInputFiles(saved);
      await originals(other).setInputFiles([...files].reverse().map((file, i) => ({ ...file, name: `renamed-${i}` })));
      await expect(dialog(other)).toContainText('照合完了');
      await apply(other).click();
      await expect(thumb(other, 1)).toHaveAccessibleName(/renamed-2 対象あり確認済み 枠2個/);
      await expect(thumb(other, 2)).toHaveAccessibleName(/renamed-1 対象なし確認済み 枠0個/);
      await expect(thumb(other, 3)).toHaveAccessibleName(/renamed-0 未確認 枠1個/);
      await expect(button(other, '元に戻す')).toBeDisabled();
      await expect(button(other, 'やり直す')).toBeDisabled();
      await expect(other.getByLabel('囲むクラス').locator('option')).toHaveText(['赤い板', '緑の板']);
      await expect(boxes(other).first()).toHaveAttribute('data-box', ids[0]!);
      await button(other, '1 赤い板').click();
      await checkBox(other, [24, 40, 108, 120]);
      expect((await downloadAnnotations(other)).buffer.equals(saved.buffer)).toBe(true);
      const pair = { id: data.images[0].id, name: 'renamed-2' };
      const negative = { id: data.images[1].id, name: 'renamed-1', boxes: [] };
      // Expected centers and sizes come from the drags on the oriented image, not the saved JSON.
      await checkTargets(other, [
        { ...pair, boxes: [['赤い板', 0.275, 0.2, 0.35, 0.2], ['赤い板', 0.7, 0.75, 0.4, 0.3]] }, negative,
      ]);
      await button(other, '枠を削除').click();
      await expect(thumb(other, 1)).toHaveAccessibleName(/未確認 枠1個/);
      await checkTargets(other, [negative]);
      await button(other, '対象ありで確認').click();
      const next = JSON.parse((await downloadAnnotations(other)).buffer.toString());
      expect(next.classes).toEqual(data.classes);
      expect(next.images).toEqual([
        { ...data.images[0], boxes: [data.images[0].boxes[1]] }, ...data.images.slice(1),
      ]);
      await checkTargets(other, [{ ...pair, boxes: [['赤い板', 0.7, 0.75, 0.4, 0.3]] }, negative]);
      await button(other, '1 赤い板').click();
      await other.getByLabel('枠 1 のクラス').selectOption({ label: '緑の板' });
      await button(other, '選択・移動').click();
      await stage(other).scrollIntoViewIfNeeded();
      const pos = await frame(image(other));
      await drag(other, pos(0.7, 0.75), pos(0.4, 0.4));
      await checkBox(other, [48, 100, 144, 220]);
      await checkTargets(other, [negative]);
      await button(other, '対象ありで確認').click();
      await checkTargets(other, [{ ...pair, boxes: [['緑の板', 0.4, 0.4, 0.4, 0.3]] }, negative]);
    }, baseURL);
  } finally { await fresh.close(); }
});

test('annotation restore keeps pending work and undo on failure or cancel, even with the same image ID', async ({ page }) => {
  const original = await generated(page);
  const second = await generated(page, true);
  const other = await generated(page, false, 'blue');
  await page.getByLabel('追加する画像').setInputFiles([original, second]);
  await expect(image(page)).toBeVisible();
  await addClass(page, '板');
  const saved = await downloadAnnotations(page);
  const at = await frame(image(page));
  await drag(page, at(0.1, 0.1), at(0.6, 0.6));
  await button(page, '対象ありで確認').click();
  const id = await boxes(page).getAttribute('data-box');
  await button(page, '拡大').click();
  await button(page, '板を改名').click();
  await page.getByLabel('新しい表示名').fill('入力中');
  await button(page, '注釈を復元').click();
  const alert = dialog(page).getByRole('alert');
  const unknown = { ...JSON.parse(saved.buffer.toString()), schemaVersion: 99 };
  await jsonInput(page).setInputFiles({ ...saved, buffer: Buffer.from(JSON.stringify(unknown)) });
  await expect(alert).toContainText('版');
  await expect(apply(page)).toHaveCount(0);
  await jsonInput(page).setInputFiles(saved);
  for (const [files, reason] of [
    [[original], '2枚'],
    [[original, original], '同じ内容'],
    [[other, second], '一致する元画像'],
    [[original, { ...second, buffer: Buffer.from('bad') }], '読み込めません'],
  ] as const) {
    await originals(page).setInputFiles([...files]);
    await expect(alert).toContainText(reason);
    await expect(apply(page)).toHaveCount(0);
  }
  await originals(page).setInputFiles([second, original]);
  await expect(apply(page)).toBeEnabled();
  await originals(page).setInputFiles([other, second]);
  await expect(alert).toContainText('一致する元画像');
  await expect(apply(page)).toHaveCount(0);
  await originals(page).setInputFiles([second, original]);
  await expect(apply(page)).toBeEnabled();
  await button(page, 'キャンセル').click();
  await expect(thumb(page, 1)).toHaveAccessibleName(/対象あり確認済み 枠1個/);
  await expect(boxes(page)).toHaveAttribute('data-box', id!);
  await expect(page.getByLabel('新しい表示名')).toHaveValue('入力中');
  await expect(button(page, '元に戻す')).toBeEnabled();
  await expect(button(page, '全体を表示')).toHaveText('125%');

  await button(page, '注釈を復元').click();
  await jsonInput(page).setInputFiles(saved);
  await originals(page).setInputFiles([original, second]);
  await apply(page).click();
  await expect(thumb(page, 1)).toHaveAccessibleName(/未確認 枠0個/);
  await expect(boxes(page)).toHaveCount(0);
  await expect(page.getByLabel('クラス名', { exact: true })).toHaveValue('');
  await expect(button(page, '元に戻す')).toBeDisabled();
  await expect(button(page, '全体を表示')).toHaveText('100%');
});

test('a read failure during annotation save preserves the annotations and undo for retry', async ({ page }) => {
  await expect(button(page, '注釈を保存')).toBeDisabled();
  await expect(page.getByText(/復元には元画像も必要/)).toBeVisible();
  await sample(page);
  const at = await frame(image(page));
  await drag(page, at(0.2, 0.1), at(0.6, 0.6));
  await button(page, '対象ありで確認').click();
  const before = await downloadAnnotations(page);
  await page.evaluate(() => {
    const decode = window.createImageBitmap;
    window.createImageBitmap = async () => {
      window.createImageBitmap = decode;
      throw new Error('read failed');
    };
  });
  let downloads = 0;
  page.on('download', () => downloads++);
  await button(page, '注釈を保存').click();
  await expect(page.getByRole('alert')).toContainText('読み込めません');
  await expect(thumb(page, 1)).toHaveAccessibleName(/対象あり確認済み 枠1個/);
  await expect(button(page, '元に戻す')).toBeEnabled();
  expect((await downloadAnnotations(page)).buffer.equals(before.buffer)).toBe(true);
  expect(downloads).toBe(1);
  await expect(page.getByRole('alert')).toHaveCount(0);
});

test('closing during image validation discards the pending restore and stops the batch', async ({ page }) => {
  const files = [await generated(page), await generated(page, true)];
  await page.getByLabel('追加する画像').setInputFiles(files);
  await expect(image(page)).toBeVisible();
  const saved = await downloadAnnotations(page);
  await addClass(page, '編集中');
  await button(page, '注釈を復元').click();
  await jsonInput(page).setInputFiles(saved);
  await page.evaluate(() => {
    window.createImageBitmap = new Proxy(window.createImageBitmap, {
      async apply(decode, receiver, args) {
        document.body.dataset.decoded = String(Number(document.body.dataset.decoded || 0) + 1);
        await new Promise<void>(resolve => window.addEventListener('continue-decode', () => resolve(), { once: true }));
        const bitmap = await Reflect.apply(decode, receiver, args);
        document.body.dataset.done = 'true';
        return bitmap;
      },
    });
  });
  await originals(page).setInputFiles(files);
  await expect(page.locator('body')).toHaveAttribute('data-decoded', '1');
  await expect(apply(page)).toHaveCount(0);
  await page.keyboard.press('Escape');
  await expect(dialog(page)).toHaveCount(0);
  await button(page, '注釈を復元').click();
  await page.evaluate(() => window.dispatchEvent(new Event('continue-decode')));
  await expect(page.locator('body')).toHaveAttribute('data-done', 'true');
  await expect(page.locator('body')).toHaveAttribute('data-decoded', '1');
  await expect(originals(page)).toHaveCount(0);
  await expect(apply(page)).toHaveCount(0);
  await button(page, 'キャンセル').click();
  await expect(button(page, '編集中を改名')).toBeVisible();
});

test('generated samples can be matched together with user-selected originals', async ({ page }) => {
  await sample(page);
  const extra = await generated(page);
  await page.getByLabel('追加する画像').setInputFiles(extra);
  await expect(thumb(page, 4)).toHaveAttribute('aria-current', 'true');
  await button(page, '対象なしで確認').click();
  await page.setViewportSize({ width: 320, height: 735 });
  const saved = await downloadAnnotations(page);
  await button(page, '注釈を復元').click();
  await jsonInput(page).setInputFiles(saved);
  await expect(dialog(page)).toContainText('生成サンプル3枚を照合済み');
  await originals(page).setInputFiles([extra, extra]);
  await expect(dialog(page).getByRole('alert')).toContainText('元画像を1枚');
  await expect(apply(page)).toHaveCount(0);
  await originals(page).setInputFiles(extra);
  await expect(apply(page)).toBeVisible();
  expect(await dialog(page).evaluate(el => el.scrollWidth <= el.clientWidth && document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await apply(page).click();
  await expect(thumb(page, 1)).toHaveAttribute('aria-current', 'true');
  await expect(thumb(page, 4)).toHaveAccessibleName(/対象なし確認済み/);
  expect((await downloadAnnotations(page)).buffer.equals(saved.buffer)).toBe(true);
});

async function visibleInEditor(element: Locator) {
  await expect(element).toBeVisible();
  expect(await element.evaluate(node => {
    const r = node.getBoundingClientRect();
    return r.top >= 0 && r.bottom <= innerHeight && r.left >= 0 && r.right <= innerWidth &&
      [r.top + 2, r.bottom - 2].every(y => node.contains(document.elementFromPoint(r.left + r.width / 2, y)));
  })).toBe(true);
}

for (const [width, height] of [[1440, 900], [390, 844], [320, 780]]) {
  test.describe(`review at ${width}px`, () => {
    const touch = width < 600;
    test.use({ viewport: { width, height }, hasTouch: touch, isMobile: touch, deviceScaleFactor: touch ? 2 : 1 });

    test('corrects either of two overlapping boxes and moves to the named next image', async ({ page }) => {
      const press = (target: Locator) => touch ? target.tap() : target.click();
      const check = button(page, '対象ありで確認');
      await sample(page);
      await addClass(page, '葉');
      await page.getByLabel('囲むクラス').selectOption({ label: '果物' });
      await page.evaluate(() => scrollTo(0, 0));
      await visibleInEditor(button(page, '注釈を保存'));
      await visibleInEditor(button(page, '学習入力を確認'));
      await expect(button(page, '注釈を保存')).toHaveAccessibleDescription(/手動保存.*復元には元画像も必要/);
      await visibleInEditor(page.getByLabel('囲むクラス'));
      await visibleInEditor(stage(page));
      // The sample fills the available width except for the corner handles.
      expect((await image(page).boundingBox())!.width).toBeGreaterThanOrEqual(touch ? width - 40 : 800);
      const at = await frame(image(page));
      const now = Date.now() / 1000;
      for (const lift of [now - .5, now]) {
        if (touch) await touchDrag(page, at(.18, .25), at(.57, .7), { lift });
        else await drag(page, at(.18, .25), at(.57, .7));
      }
      const ids = await boxes(page).evaluateAll(els => els.map(el => el.getAttribute('data-box')));
      expect(ids).toHaveLength(2);
      await visibleInEditor(check);
      await press(check);
      await expect(page.getByText('未確認 2枚', { exact: true })).toBeVisible();
      const first = button(page, '1 果物');
      await press(first);
      await expect(first).toHaveAttribute('aria-pressed', 'true');
      await expect(boxes(page).first()).toHaveAttribute('data-active', 'true');
      await expect(boxes(page).last()).toHaveAttribute('data-active', 'false');
      await page.getByLabel('枠 1 のクラス').selectOption({ label: '葉' });
      await expect(button(page, '1 葉')).toBeVisible();
      await expect(button(page, '2 果物')).toBeVisible();
      await expect(page.getByText('未確認 3枚', { exact: true })).toBeVisible();
      if (touch) await press(button(page, '元に戻す'));
      else await stage(page).press('Control+z');
      await expect(first).toBeVisible();
      await expect(thumb(page, 1)).toHaveAccessibleName(/未確認 枠2個/);
      await press(check);
      const next = page.getByRole('button', { name: /次の未確認.*画像2.*果物.png/ });
      await visibleInEditor(next);
      await press(next);
      await expect(thumb(page, 2)).toHaveAttribute('aria-current', 'true');
      await visibleInEditor(stage(page));
      await expect(boxes(page)).toHaveCount(0);
      await expect(button(page, '元に戻す')).toBeDisabled();
      await expect(page.getByLabel('囲むクラス').locator('option:checked')).toHaveText('果物');
      await press(button(page, '前の画像'));
      await expect(thumb(page, 1)).toHaveAccessibleName(/対象あり確認済み 枠2個/);
      expect(await boxes(page).evaluateAll(els => els.map(el => el.getAttribute('data-box')))).toEqual(ids);
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
      const data = JSON.parse((await downloadAnnotations(page)).buffer.toString());
      expect(data.images[0]).toMatchObject({ review: 'complete', boxes: ids.map(id => ({ id, classId: data.classes[0].id })) });
      expect(data.images[1].review).toBe('unreviewed');
      await press(button(page, '学習入力を確認'));
      await visibleInEditor(received(page));
      await expect(received(page).locator('dt')).toHaveText(['果物', '果物']);
      await press(targetDialog(page).getByRole('button', { name: '閉じる' }));
      await expect(targetDialog(page)).toHaveCount(0);
    });
  });
}

test('image keys stop at the ends and editing text does not navigate or confirm an image', async ({ page }) => {
  await sample(page);
  const next = button(page, '次の画像');
  await next.click();
  await page.keyboard.press('ArrowRight');
  await expect(next).toBeDisabled();
  await expect(next).toBeFocused();
  await page.keyboard.press('ArrowLeft');
  await expect(thumb(page, 2)).toHaveAttribute('aria-current', 'true');
  const input = page.getByLabel('クラス名', { exact: true });
  await input.fill('編集途中');
  await input.press('ArrowLeft');
  await expect(thumb(page, 2)).toHaveAttribute('aria-current', 'true');
  await button(page, '対象なしで確認').click();
  await thumb(page, 1).click();
  await button(page, '対象なしで確認').click();
  await page.getByRole('button', { name: /次の未確認.*画像3/ }).click();
  await expect(thumb(page, 3)).toHaveAttribute('aria-current', 'true');
  await expect(input).toHaveValue('編集途中');
  await button(page, '対象なしで確認').click();
  await expect(page.getByText('すべて確認済み', { exact: true })).toBeVisible();
  await expect(page.getByRole('button', { name: /次の未確認/ })).toHaveCount(0);
  await thumb(page, 1).click();
  await button(page, '確認を解除').click();
  await thumb(page, 3).click();
  await page.getByRole('button', { name: /次の未確認.*画像1/ }).click();
  await expect(thumb(page, 1)).toHaveAttribute('aria-current', 'true');
  await expect(thumb(page, 1)).toHaveAccessibleName(/未確認/);
});

test.describe('touch zoom', () => {
  test.use({ viewport: { width: 320, height: 780 }, hasTouch: true, isMobile: true, deviceScaleFactor: 2 });

  test('keeps EXIF-oriented corners and saved coordinates after zoom and a viewport change', async ({ page }) => {
    await page.getByLabel('追加する画像').setInputFiles(await generated(page, true));
    await expect(image(page)).toBeVisible();
    await button(page, 'クラスを作成').tap();
    await expect(page.getByLabel('クラス名', { exact: true })).toBeFocused();
    await addClass(page, '赤い板');
    await visibleInEditor(stage(page));
    const start = (await image(page).boundingBox())!;
    await button(page, '拡大').tap();
    await button(page, '拡大').tap();
    await expect(button(page, '全体を表示')).toHaveText('150%');
    expect((await image(page).boundingBox())!.width).toBeCloseTo(start.width * 1.5, 0);
    const at = await frame(image(page));
    const edges: Edges = [60, 100, 210, 300];
    await touchDrag(page, at(.25, .25), at(.875, .75), { lift: Date.now() / 1000 });
    await checkBox(page, edges);
    await button(page, '全体を表示').tap();
    await checkBox(page, edges);
    await page.setViewportSize({ width: 780, height: 320 });
    await expect.poll(async () => (await image(page).boundingBox())!.height).toBeLessThan(start.height);
    await checkBox(page, edges);
    await button(page, '対象ありで確認').tap();
    const { images: [saved] } = JSON.parse((await downloadAnnotations(page)).buffer.toString());
    expect(saved).toMatchObject({ width: 240, height: 400, review: 'complete' });
    const [{ x0, y0, x1, y1 }] = saved.boxes;
    [x0 * 240, y0 * 400, x1 * 240, y1 * 400].forEach((v, i) => expect(Math.abs(v - edges[i])).toBeLessThanOrEqual(2));
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  });
});

test('keeps the current thumbnail in the strip with long names and two-digit image numbers', async ({ page }) => {
  const inStrip = (index: number) => thumb(page, index).evaluate(el => {
    const item = el.getBoundingClientRect(), list = el.parentElement!.getBoundingClientRect();
    return item.left >= list.left && item.right <= list.right && item.top >= list.top && item.bottom <= list.bottom;
  });
  const files = await Promise.all(Array.from({ length: 12 }, (_, i) => generated(page, false, `rgb(${i * 20},0,0)`)));
  await page.getByLabel('追加する画像').setInputFiles(files.map((f, i) => ({ ...f, name: '長い名前'.repeat(15) + i + '.png' })));
  await expect(image(page)).toBeVisible();
  await addClass(page, '対象'.repeat(40));
  await thumb(page, 1).focus();
  for (let i = 1; i < 12; i++) await page.keyboard.press('ArrowRight');
  await expect(thumb(page, 12)).toBeFocused();
  await expect(thumb(page, 12)).toHaveAttribute('aria-current', 'true');
  await visibleInEditor(thumb(page, 12));
  await page.setViewportSize({ width: 1152, height: 864 });
  await visibleInEditor(page.getByLabel('囲むクラス'));
  await visibleInEditor(button(page, '対象なしで確認'));
  await page.setViewportSize({ width: 320, height: 780 });
  await expect.poll(() => inStrip(12), { timeout: 2000 }).toBe(true);
  await button(page, '前の画像').click();
  await expect(thumb(page, 11)).toHaveAttribute('aria-current', 'true');
  await visibleInEditor(stage(page));
  await button(page, '対象なしで確認').click();
  await visibleInEditor(page.getByRole('button', { name: /次の未確認.*画像12/ }));
  expect(await inStrip(11)).toBe(true);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});
