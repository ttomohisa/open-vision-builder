import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { promisify } from 'node:util';
import type { Page } from '@playwright/test';
import { unzipSync } from 'fflate';
import type { RunSummary } from '../../src/protocol.ts';
import { recipe, sha } from '../classification-perf/fixtures.ts';
import type { Dataset } from '../classification-perf/project.ts';

type Cpu = { version: string; maxAbs: number; mismatches: number };
type Proof = { modelSha256: string; resultsSha256: string; jobs: number; downloads: number; cpu?: Cpu };
export type Evidence = Record<string, Proof>;

export function checkOutput(proofs: Evidence, key: string, data: Dataset, result: RunSummary) {
  assert(result.backend === 'wasm' && result.epochs === recipe.epochs && result.losses.length === recipe.epochs);
  assert(result.losses.every(Number.isFinite) && Number.isFinite(result.weightDeltaL2) && result.weightDeltaL2 > 0);
  assert(result.trainingCount === data.train && result.testCount === data.test);
  // UUIDs differ across contexts. Compare the ordered evaluation outputs
  // against the fixed split, with exactly the same targets and scores.
  const predictions = result.predictions.map(({ actual, predicted, scores }) => {
    assert(scores.length === recipe.labels.length && scores.every(Number.isFinite));
    return { actual, predicted, scores };
  });
  assert.deepEqual(predictions.map(p => p.actual), data.items.filter(s => s.split === 'test').map(s => s.label));
  const resultsSha256 = sha(JSON.stringify([result.losses, result.weightDeltaL2, predictions]));
  const { modelSha256 } = result;
  assert.match(modelSha256, /^[0-9a-f]{64}$/);
  const proof = proofs[key] ??= { modelSha256, resultsSha256, jobs: 0, downloads: 0 };
  assert.equal(modelSha256, proof.modelSha256, 'Complete ONNX changed');
  assert.equal(resultsSha256, proof.resultsSha256, 'Loss, weight update or predictions changed');
  proof.jobs++;
  return proof;
}

export async function checkKit(page: Page, out: string, proof: Proof, data: Dataset) {
  const downloading = page.waitForEvent('download');
  await page.locator('.download-button').click();
  const kit = await downloading;
  assert.equal(kit.suggestedFilename(), 'open-vision-model.zip');
  const files = unzipSync(readFileSync(await kit.path()));
  const report = JSON.parse(new TextDecoder().decode(files['report.json']));
  assert.deepEqual(report.labels, recipe.labels);
  assert.deepEqual(JSON.parse(new TextDecoder().decode(files['labels.json'])), recipe.labels);
  assert(report.verification.native.passed && report.verification.export.passed);
  assert.equal(report.verification.export.images, data.test + 1);
  assert(report.environment.threads === 1 && report.environment.crossOriginIsolated === false);
  assert.equal(report.artifact.sha256, proof.modelSha256);
  assert.equal(sha(files['model.onnx']), proof.modelSha256);
  proof.downloads++;
  // CPU verification once per distinct, hash-checked complete ONNX.
  if (proof.cpu) return;
  const folder = join(out, proof.modelSha256);
  mkdirSync(folder);
  const model = join(folder, 'model.onnx'), fixture = join(folder, 'report.json');
  writeFileSync(model, files['model.onnx']);
  writeFileSync(fixture, files['report.json']);
  const { stdout } = await promisify(execFile)('.venv/bin/python', [
    'scripts/predict.py', '--model', model, '--verify-report', fixture,
  ], { timeout: 15000 });
  const result = JSON.parse(stdout);
  assert(result.passed && result.executionProvider === 'CPUExecutionProvider');
  assert.equal(result.modelSha256, proof.modelSha256);
  assert.equal(result.comparison.mismatchedValues, 0);
  proof.cpu = { version: result.onnxruntimeVersion, maxAbs: result.comparison.maxAbsoluteError,
    mismatches: result.comparison.mismatchedValues };
}
