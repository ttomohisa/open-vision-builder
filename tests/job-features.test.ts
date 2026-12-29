import { describe, expect, it } from 'vitest';
import { featureSpace, lookup, TabFeatures, validVector, type FrozenFeature } from '../scripts/classification-job-cache/job-features';

const space = 'a'.repeat(64);
const sample = () => ({ id: 'id', name: 'same.png', file: new Blob(['image']) });
const feature = (i = 1): FrozenFeature => ({
  space, inputHash: i.toString(16).padStart(64, '0'), values: new Float32Array(1280).fill(i),
});
const entry = (index: number) => ({ index, feature: feature(index) });

describe('frozen classification features', () => {
  it('keys on actual graph, preprocessing and output binding, independent of the head', () => {
    const spec = {
      artifact: { sha256: '0'.repeat(64), file: 'backbone.onnx', bytes: 1024 },
      input: { name: 'images', shape: [1, 3, 224, 224], mean: [0.485], std: [0.229], resize: 'bilinear' },
      features: { name: 'features', size: 1280 },
    };
    const key = featureSpace(spec);
    expect(featureSpace({ ...spec, artifact: { ...spec.artifact, sha256: '1'.repeat(64) } })).not.toBe(key);
    for (const change of [{ shape: [1, 3, 128, 128] }, { resize: 'other' }, { mean: [0] }, { std: [1] }, { name: 'other' }]) {
      expect(featureSpace({ ...spec, input: { ...spec.input, ...change } })).not.toBe(key);
    }
    for (const change of [{ name: 'other' }, { size: 256 }]) {
      expect(featureSpace({ ...spec, features: { ...spec.features, ...change } })).not.toBe(key);
    }
    const previous = feature();
    expect(lookup(previous, space, previous.inputHash)).toBe(previous.values);
    expect(lookup(previous, space, feature(2).inputHash)).toBeUndefined();
    expect(lookup(previous, 'b'.repeat(64), previous.inputHash)).toBeUndefined();
    expect(lookup(undefined, space, previous.inputHash)).toBeUndefined();
  });

  it('retains only complete current files, even for identical IDs and names', () => {
    const cache = new TabFeatures();
    const a = sample(), b = sample(), next = sample();
    cache.publish([a, b], [entry(0), entry(1)]);
    const selected = cache.select([b, a, next]);
    expect(selected[0]?.values[0]).toBe(1);
    expect(selected[1]?.values[0]).toBe(0);
    expect(selected[2]).toBeUndefined();
    cache.remove(a.file);
    expect(cache.select([a])[0]).toBeUndefined();
    cache.publish([next, b], [entry(0)]);
    expect(cache.select([b])[0]).toBe(selected[0]);
    cache.clear();
    expect(cache.select([next, b])).toEqual([undefined, undefined]);
  });

  it('isolates a failed or cancelled job and replaces a changed feature space only in full', () => {
    const cache = new TabFeatures(), images = [sample(), sample()];
    cache.publish(images, [entry(0), entry(1)]);
    const previous = structuredClone(cache.select(images));
    previous[1]!.values.fill(-123);
    expect(cache.select(images)[1]!.values[0]).toBe(1);
    const replacement = { ...feature(), space: 'b'.repeat(64) };
    cache.publish(images, [{ index: 1, feature: replacement }]);
    expect(cache.select(images).every(f => !f)).toBe(true);
    cache.publish(images, images.map((_, index) => ({ index, feature: { ...feature(index), space: replacement.space } })));
    expect(cache.select(images).every(f => f?.space === replacement.space)).toBe(true);
  });

  it('bounds both entry count and retained backing buffers', () => {
    const cache = new TabFeatures(), images = Array.from({ length: 64 }, sample);
    const updates = images.map((_, i) => entry(i));
    cache.publish(images, updates);
    const retained = cache.select(images);
    expect(retained.reduce((n, f) => n + f!.values.buffer.byteLength, 0)).toBe(327680);
    cache.publish([...images, sample()], [entry(64)]);
    expect(cache.select(images).every(f => !f)).toBe(true);
    for (const values of [new Float32Array(1279), new Float32Array(1281), new Float32Array(8192).subarray(1, 1281),
      new Float32Array(1280).fill(NaN), new Float32Array(1280).fill(Infinity)]) {
      expect(validVector(values)).toBe(false);
      cache.publish([images[0]], [{ index: 0, feature: { ...feature(), values } }]);
      expect(cache.select(images)[0]).toBeUndefined();
      expect(lookup({ ...feature(), values }, space, feature().inputHash)).toBeUndefined();
    }
  });

  it('discards incomplete or ambiguous deltas', () => {
    const images = [sample(), sample()];
    for (const updates of [[entry(0)], [entry(0), entry(0)], [entry(-1), entry(1)], [entry(1), entry(2)],
      [entry(0), { index: 1, feature: { ...feature(), inputHash: '' } }]]) {
      const cache = new TabFeatures();
      cache.publish(images, updates);
      expect(cache.select(images)).toEqual([undefined, undefined]);
    }
  });
});
