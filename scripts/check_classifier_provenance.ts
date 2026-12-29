#!/usr/bin/env node
// Developer-only. No browser, images, inference, conversion or writes.
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import * as http from 'node:http';
import { resolve } from 'node:path';
import { isDeepStrictEqual, parseArgs } from 'node:util';
import { inspectPreparedArtifact, validatePlan } from './classification-real-state.mjs';

const root = resolve(import.meta.dirname, '..');
const pages = 'https://ttomohisa.github.io/open-vision-builder/';
const directory = 'models/mobilenetv4-small/';
const sha256 = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');
const json = (bytes: Buffer) => JSON.parse(bytes.toString('utf8'));
type Site = 'public' | 'dist' | 'pages';
type Read = (site: Site, path: string) => Promise<Buffer>;
type Plan = typeof import('../tests/fixtures/classification-real-plan.json');

async function measurement() {
  const [planBytes, data, evidenceBytes] = await Promise.all([
    readFile(resolve(root, 'tests/fixtures/classification-real-plan.json')),
    readFile(resolve(root, 'tests/fixtures/classification-real-data.json')),
    readFile(resolve(root, 'docs/verification/evidence/2026-10-25-classification-real-images.json')),
  ]);
  const plan: Plan = json(planBytes);
  validatePlan(plan, json(data), sha256(data));
  const { preregistration, comparison, originalController, actualWorkerSummary } = json(evidenceBytes);
  const planSha256 = sha256(planBytes);
  if (planSha256 !== preregistration.planSha256 ||
      comparison.sourceModelSha256 !== plan.model.onnxSha256 ||
      originalController.sourceModelSha256 !== plan.model.onnxSha256 ||
      comparison.modelSha256 !== actualWorkerSummary.modelSha256) {
    throw new Error('Plan does not match the saved #7 measurement');
  }
  return { plan, record: {
    commit: preregistration.commit, planSha256, ...plan.model,
    scientificComparisonPassed: comparison.passed, controllerStatus: originalController.status,
    exportedOnnx: { sha256: comparison.modelSha256, bytes: actualWorkerSummary.modelBytes },
  } };
}

// Only fixed paths; neither metadata nor local files supply URLs or request bodies.
const readAsset: Read = async (site, path) => {
  if (site !== 'pages') return readFile(resolve(root, site, path));
  const response = await fetch(pages + path, { redirect: 'error', cache: 'no-store', signal: AbortSignal.timeout(60_000) });
  if (response.status !== 200) throw new Error(`HTTP ${response.status}`);
  return Buffer.from(await response.arrayBuffer());
};

async function inspect(site: Site, read: Read, plan: Plan) {
  const missing: string[] = [];
  async function load(file: string, optional = false) {
    try {
      return await read(site, file);
    } catch (error) {
      if (!optional || (error as NodeJS.ErrnoException).code !== 'ENOENT') missing.push(file);
      return null;
    }
  }
  async function document(file: string, optional = false) {
    const bytes = await load(file, optional);
    if (bytes) {
      try {
        const value = json(bytes);
        if (value && typeof value === 'object' && !Array.isArray(value)) return value;
      } catch { /* Record the invalid document and continue with the other files. */ }
      missing.push(file);
    }
    return null;
  }
  const build = site === 'public' ? null : await document('build-info.json', site === 'dist');
  const manifest = await document(directory + 'model.json');
  const preparation = await document(directory + 'preparation.json');
  const bytes = await load(directory + 'backbone.onnx');
  const commit = typeof build?.commit === 'string' && /^[a-f0-9]{40}$/.test(build.commit) ? build.commit : null;
  if (build && (!commit || build.schemaVersion !== 1 ||
      (site === 'pages' && !isDeepStrictEqual(build, await document('build-info.json'))))) {
    if (!missing.includes('build-info.json')) missing.push('build-info.json');
  }
  const environment = preparation?.environment;
  if (preparation && (!environment?.platform ||
      !['python', 'torch', 'timm', 'onnx'].every(name => typeof environment.toolVersions?.[name] === 'string' &&
        environment.toolVersions[name]))) missing.push(directory + 'preparation.json');

  const actual = bytes && { bytes: bytes.length, sha256: sha256(bytes) };
  const artifact = manifest?.artifact, source = manifest?.source;
  const identity = inspectPreparedArtifact(manifest ?? {}, actual?.sha256 ?? '', plan);
  const report = {
    ...(site !== 'public' && { buildCommit: commit }),
    source: source ? { modelId: source.modelId, revision: source.revision, sha256: source.sha256 } : null,
    sourceMatchesPlan: manifest ? identity.checkpointMatches && source.modelId === plan.model.id &&
      source.file === 'model.safetensors' : null,
    actual,
    manifest: artifact ? { file: artifact.file, bytes: artifact.bytes, sha256: artifact.sha256 } : null,
    manifestMatches: manifest && actual ? manifest.schemaVersion === 1 && manifest.id === 'mobilenetv4-small' &&
      identity.manifestHashMatches && artifact.file === 'backbone.onnx' && artifact.bytes === actual.bytes : null,
    preparationMatches: manifest && preparation ? preparation.status === 'native-to-onnx-verified' &&
      isDeepStrictEqual(preparation.source, source) && isDeepStrictEqual(preparation.artifact, artifact) : null,
    conversionEnvironment: environment ?? null,
    measurementModelMatches: actual ? identity.measurementModelMatches : null,
    missingOrInvalid: missing,
  };
  return { report, bytes };
}

export async function check(plan: Plan, target: string, read: Read = readAsset) {
  if (!['local', 'pages', 'both'].includes(target)) throw new Error('Expected --target local, pages or both');
  const prepared = target !== 'pages' ? await inspect('public', read, plan) : null;
  const built = target !== 'pages' ? await inspect('dist', read, plan) : null;
  const deployed = target !== 'local' ? await inspect('pages', read, plan) : null;
  const reports = [prepared, built, deployed].flatMap(item => item ? [item.report] : []);
  const preparedMatchesBuild = prepared?.bytes && built?.bytes ? prepared.bytes.equals(built.bytes) : null;
  const buildMatchesPages = built?.bytes && deployed?.bytes ? built.bytes.equals(deployed.bytes) : null;
  const unavailable = reports.some(item => item.missingOrInvalid.length);
  const inconsistent = preparedMatchesBuild === false ||
    reports.some(item => !item.sourceMatchesPlan || !item.manifestMatches || !item.preparationMatches);
  const status = unavailable ? 'unavailable' : inconsistent ? 'inconsistent' :
    reports.every(item => item.measurementModelMatches) ? 'match' : 'different';
  return {
    status, prepared: prepared?.report, build: built?.report,
    pages: deployed && { url: pages, ...deployed.report },
    preparedMatchesBuild, buildMatchesPages,
  };
}

if (import.meta.main) {
  try {
    const { values: { target } } = parseArgs({ options: { target: { type: 'string', default: 'local' } } });
    if (target !== 'local') http.setGlobalProxyFromEnv?.();
    const gitCommit = execFileSync('git', ['rev-parse', 'HEAD'], { cwd: root, encoding: 'utf8' }).trim();
    const { plan, record } = await measurement();
    const result = await check(plan, target);
    console.log(JSON.stringify({ schemaVersion: 1, checkedAt: new Date().toISOString(), gitCommit,
      measurement: record, ...result }, null, 2));
    process.exitCode = result.status === 'match' ? 0 : result.status === 'different' ? 1 : 2;
  } catch (error) {
    console.log(JSON.stringify({ status: 'unavailable', error: (error as Error).message }));
    process.exitCode = 2;
  }
}
