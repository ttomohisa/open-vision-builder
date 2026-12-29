import { createHash } from 'node:crypto';
import { describe, expect, it } from 'vitest';
import { check } from '../scripts/check_classifier_provenance.ts';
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
