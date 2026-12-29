import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { create, toBinary } from '@bufbuild/protobuf';
import { ModelProtoSchema } from 'onnx-buf';
import { describe, expect, it } from 'vitest';
import { check } from '../scripts/check_classifier_provenance.ts';
import { compareClassifierOnnx } from '../scripts/compare_classifier_onnx.ts';
import plan from './fixtures/classification-real-plan.json';

const directory = 'models/mobilenetv4-small/';
const measured = Buffer.from('measured');
const rebuilt = Buffer.from('rebuilt!');
const digest = (bytes: Buffer) => createHash('sha256').update(bytes).digest('hex');
const fixed = { ...plan, model: { ...plan.model, onnxSha256: digest(measured) } };
const commit = '1'.repeat(40);
const environment = { platform: 'test', toolVersions: { python: '3.12', torch: '2.6.0+cpu', timm: '1.0.15', onnx: '1.17.0' } };
const encode = (data: unknown) => Buffer.from(JSON.stringify(data));

function fixture(bytes = measured) {
  const source = { modelId: plan.model.id, file: 'model.safetensors',
    revision: plan.model.sourceRevision, sha256: plan.model.checkpointSha256 };
  const artifact = { file: 'backbone.onnx', bytes: bytes.length, sha256: digest(bytes) };
  const manifest = { schemaVersion: 1, id: 'mobilenetv4-small', source, artifact };
  const files = new Map([
    [directory + 'backbone.onnx', bytes],
    [directory + 'model.json', encode(manifest)],
    [directory + 'preparation.json', encode({ source, artifact, environment, status: 'native-to-onnx-verified' })],
    ['build-info.json', encode({ schemaVersion: 1, commit })],
  ]);
  const read = async (site: string, file: string) => {
    const payload = files.get(file);
    if (!payload || (file === 'build-info.json' && site !== 'pages')) {
      throw Object.assign(new Error('missing'), { code: 'ENOENT' });
    }
    return payload;
  };
  return { files, read, manifest };
}

describe('classification backbone provenance without inference or network', () => {
  it('reports the real #7 comparison and controller separately on the command line', () => {
    const folder = mkdtempSync(join(tmpdir(), 'classifier-build-'));
    const run = () => spawnSync(process.execPath, ['scripts/check_classifier_provenance.ts', '--build-dir', folder],
      { encoding: 'utf8' });
    try {
      const missing = run();
      expect(missing.status).toBe(2);
      expect(JSON.parse(missing.stdout)).toMatchObject({ status: 'unavailable', build: { actual: null } });
      mkdirSync(join(folder, directory), { recursive: true });
      for (const [file, bytes] of fixture(tiny()).files) writeFileSync(join(folder, file), bytes);
      const rebuilt = run();
      expect(rebuilt.status).toBe(1);
      expect(JSON.parse(rebuilt.stdout)).toMatchObject({
        status: 'different', measurement: { ...plan.model, scientificComparisonPassed: true, controllerStatus: 'error' },
        build: { manifestMatches: true, measurementModelMatches: false },
      });
    } finally {
      rmSync(folder, { recursive: true, force: true });
    }
  });

  it('verifies actual bytes, source and preparation separately from the Pages commit', async () => {
    const { read } = fixture();
    expect(await check(fixed, 'both', read)).toMatchObject({
      status: 'match', preparedMatchesBuild: true, buildMatchesPages: true,
      build: { buildCommit: null },
      pages: { buildCommit: commit, sourceMatchesPlan: true, manifestMatches: true,
        preparationMatches: true, measurementModelMatches: true, conversionEnvironment: environment,
        actual: { bytes: measured.length, sha256: digest(measured) } },
    });
  });

  it('distinguishes a self-consistent rebuild from the fixed measurement, even at the same size', async () => {
    expect(await check(fixed, 'both', fixture(rebuilt).read)).toMatchObject({
      status: 'different', preparedMatchesBuild: true, buildMatchesPages: true,
      pages: { manifestMatches: true, sourceMatchesPlan: true, measurementModelMatches: false },
      differences: [{ sha256: digest(rebuilt), graphMatches: null, initializerValuesMatch: null,
        metadataMatches: null, reason: 'measurement-onnx-unavailable' }],
    });
  });

  it('uses bytes, not manifest claims, for the measurement and integrity checks', async () => {
    const { files, read } = fixture(rebuilt);
    files.set(directory + 'backbone.onnx', measured);
    expect(await check(fixed, 'pages', read)).toMatchObject({
      status: 'inconsistent', pages: { manifestMatches: false, measurementModelMatches: true },
    });
  });

  it('rejects an incorrect size, filename or source even when the declared hash matches', async () => {
    for (const change of [{ bytes: 0 }, { file: '../model.onnx' }, { revision: 'a'.repeat(40) }, { sha256: 'a'.repeat(64) }]) {
      const { files, read, manifest } = fixture();
      Object.assign('file' in change || 'bytes' in change ? manifest.artifact : manifest.source, change);
      files.set(directory + 'model.json', encode(manifest));
      const result = await check(fixed, 'local', read);
      expect(result.status).toBe('inconsistent');
      expect(result.prepared?.measurementModelMatches).toBe(true);
    }
  });

  it('preserves available observations if the comparison target is missing', async () => {
    const { read } = fixture();
    const result = await check(fixed, 'both', async (site, file) => {
      if (site === 'pages' && file.endsWith('.onnx')) throw new Error('HTTP 404');
      return read(site, file);
    });
    expect(result).toMatchObject({
      status: 'unavailable', buildMatchesPages: null, preparedMatchesBuild: true,
      pages: { actual: null, manifestMatches: null, measurementModelMatches: null,
        missingOrInvalid: [directory + 'backbone.onnx'] },
    });
  });

  it('treats cache bytes, manifest claims and the measurement as independent evidence', async () => {
    const { files, read } = fixture();
    const result = await check(fixed, 'local', read);
    expect(result.cachedCheckpoint).toBeNull();
    files.set('model.safetensors', Buffer.from('bad checkpoint'));
    expect(await check(fixed, 'local', read)).toMatchObject({
      status: 'inconsistent', cachedCheckpoint: { matchesPlan: false },
      prepared: { sourceMatchesPlan: true, measurementModelMatches: true },
    });
    expect(await check(fixed, 'pages', read)).toMatchObject({ status: 'match', cachedCheckpoint: null });
  });

  it('does not attribute another preparation record or a partial environment to a build', async () => {
    const { read, files, manifest } = fixture();
    const file = directory + 'preparation.json';
    const { source, artifact } = manifest;
    const code = { gitCommit: '2'.repeat(40), prepareScriptSha256: '3'.repeat(64) };
    const record = { source, artifact, environment, code, status: 'native-to-onnx-verified' };
    files.set(file, encode(record));
    expect((await check(fixed, 'pages', read)).pages).toMatchObject({
      buildCommit: commit, preparationCommit: code.gitCommit, prepareScriptSha256: code.prepareScriptSha256,
    });
    files.set(file, encode({ ...record, artifact: { ...artifact, sha256: digest(rebuilt) } }));
    expect(await check(fixed, 'pages', read)).toMatchObject({
      status: 'inconsistent', pages: { preparationMatches: false, manifestMatches: true },
    });
    for (const invalid of [Buffer.from('{'), encode(null), encode({ ...record, environment: { toolVersions: {} } })]) {
      files.set(file, invalid);
      expect(await check(fixed, 'pages', read)).toMatchObject({ status: 'unavailable', pages: { missingOrInvalid: [file] } });
    }
  });

  it('rejects a stale dist even when each directory is internally consistent', async () => {
    const original = fixture(), stale = fixture(rebuilt);
    const result = await check(fixed, 'local', (site, path) =>
      (site === 'dist' ? stale : original).read(site, path));
    expect(result).toMatchObject({ status: 'inconsistent', preparedMatchesBuild: false });
  });

  it('does not qualify a missing or changing Pages build or missing conversion evidence', async () => {
    for (const file of ['build-info.json', directory + 'model.json', directory + 'preparation.json']) {
      const { read, files } = fixture();
      files.delete(file);
      expect((await check(fixed, 'pages', read)).status).toBe('unavailable');
    }
    let builds = 0;
    const { read } = fixture();
    const result = await check(fixed, 'pages', async (site, file) =>
      file === 'build-info.json' ? encode({ schemaVersion: 1, commit: String(++builds).repeat(40) }) : read(site, file));
    expect(result.status).toBe('unavailable');
  });
});

function tiny({ op = 'Mul', weight = 1, producer = 'test', raw = false, dims = [1n], extra = {} } = {}) {
  const data = Buffer.alloc(4);
  data.writeFloatLE(weight);
  const value = (name: string) => ({ name, type: { value: { case: 'tensorType' as const,
    value: { elemType: 1, shape: { dim: [{ value: { case: 'dimValue' as const, value: 1n } }] } } } } });
  return Buffer.from(toBinary(ModelProtoSchema, create(ModelProtoSchema, {
    irVersion: 8n, opsetImport: [{ domain: '', version: 17n }], producerName: producer,
    graph: { name: 'test', input: [value('input')], output: [value('output')],
      node: [{ name: 'apply', opType: op, input: ['input', 'w'], output: ['output'] }],
      initializer: [{ name: 'w', dataType: 1, dims, ...(raw ? { rawData: data } : { floatData: [weight] }), ...extra }] },
  })));
}

describe('static comparison with a verified measurement file', () => {
  const reference = tiny();
  const pinned = { ...plan, model: { ...plan.model, onnxSha256: digest(reference) } };

  it('requires the full measurement hash and refuses an unsupported comparison', async () => {
    await expect(check(pinned, 'pages', fixture().read, { measured: rebuilt })).rejects.toThrow(/pinned/);
    expect(await check(pinned, 'pages', fixture().read, { measured: reference })).toMatchObject({
      status: 'unavailable', differences: [{ graphMatches: null, initializerValuesMatch: null, metadataMatches: null }],
    });
  });

  it('rejects external and ambiguous tensor payloads', () => {
    for (const extra of [{ dataLocation: 1 }, { int32Data: [1] }, { rawData: Buffer.alloc(4) }]) {
      expect(() => compareClassifierOnnx(reference, tiny({ extra }))).toThrow(/embedded FP32/);
    }
  });

  it('keeps the byte mismatch even if only the protobuf storage differs', async () => {
    const result = await check(pinned, 'both', fixture(tiny({ raw: true })).read, { measured: reference });
    expect(result).toMatchObject({ status: 'different', differences: [
      { graphMatches: true, initializerValuesMatch: true, changedInitializers: 0, metadataMatches: true },
    ] });
  });

  it('uses an extracted CI build as the measured side without mixing in local assets', async () => {
    const archive = fixture(reference), deployed = fixture(tiny({ weight: 2 }));
    const readBuild = (path: string) => archive.read('pages', path);
    const result = await check(pinned, 'both', (site, path) => {
      expect(site).toBe('pages');
      return deployed.read(site, path);
    }, { readBuild });
    expect(result).toMatchObject({
      status: 'different', buildSource: 'archive', preparedMatchesBuild: null, buildMatchesPages: false,
      build: { buildCommit: commit, measurementModelMatches: true }, pages: { measurementModelMatches: false },
      differences: [{ graphMatches: true, initializers: 1, changedInitializers: 1,
        comparedValues: 1, changedValues: 1, maxAbsoluteDifference: 1, metadataMatches: true }],
    });
    expect((await check(pinned, 'local', deployed.read, { readBuild })).status).toBe('match');
    archive.files.delete('build-info.json');
    expect((await check(pinned, 'local', deployed.read, { readBuild })).status).toBe('unavailable');
    await expect(check(pinned, 'pages', deployed.read, { readBuild })).rejects.toThrow(/both/);
  });

  it('distinguishes graph, FP32 value, metadata and incompatible layout changes', () => {
    expect(compareClassifierOnnx(reference, tiny({ op: 'Add' }))).toMatchObject({
      graphMatches: false, initializerValuesMatch: true, metadataMatches: true,
    });
    expect(compareClassifierOnnx(reference, tiny({ weight: 2 }))).toMatchObject({
      graphMatches: true, initializerValuesMatch: false, changedInitializers: 1, metadataMatches: true,
    });
    expect(compareClassifierOnnx(reference, tiny({ producer: 'other' }))).toMatchObject({
      graphMatches: true, initializerValuesMatch: true, metadataMatches: false,
    });
    expect(compareClassifierOnnx(reference, tiny({ dims: [] }))).toMatchObject({
      graphMatches: false, initializerLayoutMatches: false, initializerValuesMatch: null,
    });
    expect(() => compareClassifierOnnx(reference, tiny({ weight: NaN }))).toThrow(/finite/);
  });
});
