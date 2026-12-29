import { test, expect } from '@playwright/test';
import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, writeFile, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { unzipSync, strFromU8 } from 'fflate';

test('trains real pretrained features, exports a complete verified model, and invalidates edited data', async ({ page, context }) => {
  const external: string[] = [];
  const errors: string[] = [];
  context.on('request', request => {
    const url = new URL(request.url());
    if (url.protocol.startsWith('http') && url.origin !== 'http://127.0.0.1:4173') external.push(request.url());
    if (request.method() !== 'GET') external.push(`${request.method()} ${request.url()}`);
  });
  page.on('pageerror', error => errors.push(error.message));
  await page.goto('./');
  expect(await page.evaluate(() => crossOriginIsolated)).toBe(false);
  await expect(page.getByRole('button', { name: '学習してONNXを作成' })).toBeDisabled();
  await page.getByRole('button', { name: 'サンプルで試す' }).click();
  await expect(page.getByRole('button', { name: '学習してONNXを作成' })).toBeEnabled();
  await page.getByRole('button', { name: '学習してONNXを作成' }).click();
  await expect(page.getByRole('heading', { name: 'モデルを書き出せます' })).toBeVisible({ timeout: 150_000 });
  // Cancelling sample replacement must keep the trained model downloadable.
  let cancelled = false;
  page.once('dialog', async dialog => {
    cancelled = dialog.type() === 'confirm';
    await dialog.dismiss();
  });
  await page.getByRole('button', { name: 'サンプルで試す' }).click();
  expect(cancelled).toBe(true);
  const downloadPromise = page.waitForEvent('download');
  await page.getByRole('button', { name: 'モデル一式をダウンロード' }).click();
  const download = await downloadPromise;
  const path = await download.path();
  expect(path).not.toBeNull();
  const files = unzipSync(new Uint8Array(await readFile(path!)));
  const names = ['model.onnx', 'labels.json', 'manifest.json', 'report.json', 'LICENSE.txt', 'NOTICE.txt', 'MODEL_CARD.md', 'predict.py', 'README.txt'];
  expect(Object.keys(files).sort()).toEqual(names.sort());
  for (const name of names) expect(files[name].length).toBeGreaterThan(0);
  expect(strFromU8(files['NOTICE.txt'])).toContain('Further modification: Open Vision Builder');
  const report = JSON.parse(strFromU8(files['report.json']));
  expect(report.training.epochsCompleted).toBeGreaterThan(0);
  expect(report.training.weightDeltaL2).toBeGreaterThan(0);
  expect(report.metrics.testCount).toBe(4);
  expect(report.metrics.accuracy).toBeGreaterThanOrEqual(0.5);
  expect(report.verification.native.passed).toBe(true);
  expect(report.verification.export.passed).toBe(true);
  expect(report.training.scope).toBe('classifier-head-only');
  expect(files['model.onnx'].byteLength).toBeGreaterThan(9_000_000);
  await test.step('verify the extracted classifier with only its bundled reference input', async () => {
    const cwd = await mkdtemp(join(tmpdir(), 'ovb-kit-'));
    try {
      for (const name of names) await writeFile(join(cwd, name), files[name]);
      const python = existsSync('.venv/bin/python') ? resolve('.venv/bin/python') : 'python';
      const verify = (script: string) => JSON.parse(execFileSync(python, [
        '-I', script, '--model', 'model.onnx', '--verify-report', 'report.json',
      ], { cwd, encoding: 'utf8' }));
      const kit = verify('predict.py');
      expect(kit.passed).toBe(true);
      expect(kit.comparison.values).toBe(report.labels.length);
      expect(kit.comparison).toEqual(verify(resolve('scripts/predict.py')).comparison);
    } finally {
      await rm(cwd, { recursive: true, force: true });
    }
  });
  await mkdir('artifacts/browser', { recursive: true });
  await writeFile('artifacts/browser/model.onnx', files['model.onnx']);
  await writeFile('artifacts/browser/report.json', files['report.json']);
  await writeFile('artifacts/browser/labels.json', files['labels.json']);
  await writeFile('artifacts/browser/manifest.json', files['manifest.json']);
  await page.screenshot({ path: 'artifacts/browser/workflow.png', fullPage: true });
  await page.getByLabel('クラス1の名前').fill('変更したクラス');
  await expect(page.getByRole('button', { name: 'モデル一式をダウンロード' })).toHaveCount(0);
  expect(external).toEqual([]);
  expect(errors).toEqual([]);
});

test('cancelling a run does not expose a stale model', async ({ page }) => {
  await page.goto('./');
  await page.getByRole('button', { name: 'サンプルで試す' }).click();
  await page.getByRole('button', { name: '学習してONNXを作成' }).click();
  await page.getByRole('button', { name: '中断' }).click();
  await expect(page.getByText('学習を中断しました。')).toBeVisible();
  await expect(page.getByRole('button', { name: 'モデル一式をダウンロード' })).toHaveCount(0);
  await expect(page.getByRole('button', { name: '学習してONNXを作成' })).toBeEnabled();
});
