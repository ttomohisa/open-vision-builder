#!/usr/bin/env node
// Developer-only. No browser, images, inference, conversion or writes.
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import * as http from 'node:http';
import { resolve } from 'node:path';
import { isDeepStrictEqual, parseArgs } from 'node:util';
import { inspectPreparedArtifact, validatePlan } from './classification-real-state.mjs';
import { compareClassifierOnnx } from './compare_classifier_onnx.ts';

const root = resolve(import.meta.dirname, '..');
const pages = 'https://ttomohisa.github.io/open-vision-builder/';
const directory = 'models/mobilenetv4-small/';
const sha256 = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');
const json = (bytes: Buffer) => JSON.parse(bytes.toString('utf8'));
type Site = 'public' | 'dist' | 'archive' | 'pages';
type Read = (site: Site | 'cache', path: string) => Promise<Buffer>;
type Plan = typeof import('../tests/fixtures/classification-real-plan.json');
type Options = { measured?: Buffer; readBuild?: (path: string) => Promise<Buffer> };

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
  if (site === 'cache') return readFile(resolve(root, '.venv/model-source-cache', path));
  if (site !== 'pages') return readFile(resolve(root, site, path));
  const response = await fetch(pages + path, { redirect: 'error', cache: 'no-store', signal: AbortSignal.timeout(60_000) });
  if (response.status !== 200) throw new Error(`HTTP ${response.status}`);
  return Buffer.from(await response.arrayBuffer());
};

async function localCheckpoint(read: Read, plan: Plan) {
  try {
    const bytes = await read('cache', 'model.safetensors');
    const hash = sha256(bytes);
    return { bytes: bytes.length, sha256: hash, matchesPlan: hash === plan.model.checkpointSha256 };
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return null; // Optional local cache.
    throw error;
  }
}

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
    preparationCommit: preparation?.code?.gitCommit ?? null,
    prepareScriptSha256: preparation?.code?.prepareScriptSha256 ?? null,
    conversionEnvironment: environment ?? null,
    measurementModelMatches: actual ? identity.measurementModelMatches : null,
    missingOrInvalid: missing,
  };
  return { report, bytes };
}

export async function check(plan: Plan, target: string, read: Read = readAsset, options: Options = {}) {
  if (!['local', 'pages', 'both'].includes(target)) throw new Error('Expected --target local, pages or both');
  const { measured, readBuild } = options;
  if (readBuild && target === 'pages') throw new Error('Use --target both to compare an archived build with Pages');
  if (measured && sha256(measured) !== plan.model.onnxSha256) {
    throw new Error('The supplied measurement ONNX does not match the pinned #7 backbone');
  }
  // A downloaded CI build has no corresponding public/ or checkpoint cache on this machine.
  const local = !readBuild && target !== 'pages';
  const cachedCheckpoint = local ? await localCheckpoint(read, plan) : null;
  const prepared = local ? await inspect('public', read, plan) : null;
  const built = readBuild ? await inspect('archive', (_, path) => readBuild(path), plan) :
    local ? await inspect('dist', read, plan) : null;
  const deployed = target !== 'local' ? await inspect('pages', read, plan) : null;
  const assets = [prepared, built, deployed].filter(item => item !== null);
  const reports = assets.map(item => item.report);
  const preparedMatchesBuild = prepared?.bytes && built?.bytes ? prepared.bytes.equals(built.bytes) : null;
  const buildMatchesPages = built?.bytes && deployed?.bytes ? built.bytes.equals(deployed.bytes) : null;
  // Do not pair two matching rebuilds and call that a comparison with #7.
  const reference = measured ?? assets.find(item => item.report.measurementModelMatches)?.bytes;
  const different = new Map<string, Buffer>();
  for (const { report, bytes } of assets) {
    if (bytes && report.actual && !report.measurementModelMatches) different.set(report.actual.sha256, bytes);
  }
  const differences = [...different].map(([sha256, bytes]) => {
    const unknown = { sha256, graphMatches: null, initializerValuesMatch: null, metadataMatches: null };
    if (!reference) return { ...unknown, reason: 'measurement-onnx-unavailable' };
    try {
      return { sha256, ...compareClassifierOnnx(reference, bytes) };
    } catch {
      return { ...unknown, reason: 'unsupported-or-invalid-onnx' };
    }
  });
  // Preserve a proven integrity violation even if its bytes also fail to decode.
  let status = reports.every(item => item.measurementModelMatches) ? 'match' : 'different';
  if (reports.some(item => item.missingOrInvalid.length) ||
      differences.some(item => 'reason' in item && item.reason === 'unsupported-or-invalid-onnx')) {
    status = 'unavailable';
  }
  const inconsistent = reports.some(item => item.sourceMatchesPlan === false ||
    item.manifestMatches === false || item.preparationMatches === false);
  if (cachedCheckpoint?.matchesPlan === false || preparedMatchesBuild === false || inconsistent) {
    status = 'inconsistent';
  }
  return {
    status, target, cachedCheckpoint, prepared: prepared?.report, build: built?.report,
    ...(built && { buildSource: readBuild ? 'archive' : 'dist' }),
    pages: deployed && { url: pages, ...deployed.report },
    preparedMatchesBuild, buildMatchesPages, differences,
  };
}

if (process.argv[1] && resolve(process.argv[1]) === import.meta.filename) {
  try {
    const { values } = parseArgs({ options: {
      target: { type: 'string', default: 'local' }, 'measurement-onnx': { type: 'string' },
      'build-dir': { type: 'string' }, help: { type: 'boolean' },
    } });
    if (values.help) {
      console.log('node scripts/check_classifier_provenance.ts [--target local|pages|both] [--measurement-onnx FILE] [--build-dir DIR]\n' +
        'Read-only JSON audit of the public backbone. Default local checks public/ and dist/.\n' +
        'Use --build-dir for an extracted CI build with build-info.json instead of the local pair.\n' +
        'Exit 0 match, 1 different from #7, 2 inconsistent or unavailable evidence.');
      process.exit(0);
    }
    const { target, 'build-dir': directory } = values;
    if (directory === '') throw new Error('Expected a build directory');
    if (target !== 'local') http.setGlobalProxyFromEnv?.();
    const gitCommit = execFileSync('git', ['rev-parse', 'HEAD'], { cwd: root, encoding: 'utf8' }).trim();
    const { plan, record } = await measurement();
    const measured = values['measurement-onnx'] !== undefined ? await readFile(values['measurement-onnx']) : undefined;
    const readBuild = directory ? (file: string) => readFile(resolve(directory, file)) : undefined;
    const { status, ...result } = await check(plan, target, readAsset, { measured, readBuild });
    console.log(JSON.stringify({ schemaVersion: 1, status, checkedAt: new Date().toISOString(), gitCommit,
      measurement: record, ...result }, null, 2));
    process.exitCode = status === 'match' ? 0 : status === 'different' ? 1 : 2;
  } catch (error) {
    console.log(JSON.stringify({ status: 'unavailable', error: (error as Error).message }));
    process.exitCode = 2;
  }
}
