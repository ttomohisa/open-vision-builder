import { Tensor } from 'onnxruntime-web/wasm';
import { describe, expect, it } from 'vitest';
import { receiveCustomTargets } from '../src/ml/detection/custom-targets';
import { outputs } from './fixtures/custom-detector';

const one = ['z'] as const;
const two = ['z', 'a'] as const; // Stable IDs in project order, independent of display names.
const left = [0.125, 0.25, 0.25, 0.5];
const right = [0.875, 0.75, 0.25, 0.5];
const empty = {
  classIds: two, review: 'empty' as const,
  targets: { labels: new Int32Array(), boxes: new Float32Array() },
};
const single = {
  classIds: two, review: 'complete' as const,
  targets: { labels: Int32Array.of(0), boxes: Float32Array.from(left) },
};

describe('custom detector handoff without a model', () => {
  it('keeps one or two instances of the same class and the last query for K=1', () => {
    const first = { ...single, classIds: one };
    const pair = { labels: Int32Array.of(0, 0), boxes: Float32Array.of(...left, ...right) };
    const result = receiveCustomTargets(first, { classIds: one, outputs: outputs(1, 1) });
    expect(result.matches.predictionIndices).toEqual(Int32Array.of(0));
    const loss = receiveCustomTargets({ ...first, targets: pair }, { classIds: one, outputs: outputs(1, 1, 1) });
    expect(loss.matches.predictionIndices).toEqual(Int32Array.of(0, 299));
    expect(loss.targetScores).toHaveLength(300);
    expect(loss.normalizer).toBe(2);
    const negative = receiveCustomTargets({ ...empty, classIds: one }, { classIds: one, outputs: outputs(1) });
    expect(negative.matches.targetIndices).toHaveLength(0);
  });

  it('addresses K=2 scores by class ID order even when annotations are reversed', () => {
    const pair = { labels: Int32Array.of(1, 0), boxes: Float32Array.of(...right, ...left) };
    const loss = receiveCustomTargets({ ...single, targets: pair }, { classIds: two, outputs: outputs(2, 1, 2) });
    expect(loss.matches.targetIndices).toEqual(Int32Array.of(1, 0));
    expect(loss.targetScores).toHaveLength(600);
    expect(loss.targetScores.slice(0, 2)).toEqual(Float32Array.of(1, 0));
    expect(loss.targetScores.slice(-2)).toEqual(Float32Array.of(0, 1));
  });

  it('keeps only explicitly reviewed negatives and rejects inconsistent states', () => {
    const prediction = { classIds: two, outputs: outputs(2) };
    const negative = receiveCustomTargets(empty, prediction);
    expect(negative.matchedBoxes).toHaveLength(0);
    expect(negative.vflWeights).toHaveLength(600);
    expect(negative.vflWeights.every(value => value > 0)).toBe(true);
    for (const review of ['unreviewed', 'complete'] as const) {
      expect(() => receiveCustomTargets({ ...empty, review }, prediction)).toThrow('review');
    }
    for (const review of ['unreviewed', 'empty'] as const) {
      expect(() => receiveCustomTargets({ ...single, review }, prediction)).toThrow('review');
    }
  });

  it('rejects mismatched, blank, missing and duplicate IDs, even if both sides agree', () => {
    const prediction = { classIds: two, outputs: outputs(2, 1) };
    for (const classIds of [['z', '?'], ['a', 'z'], one]) {
      expect(() => receiveCustomTargets({ ...single, classIds }, prediction)).toThrow('class ID');
    }
    for (const classIds of [['z', 'z'], ['z', ' '], new Array<string>(1), [], ['z', 'a', 'b']]) {
      expect(() => receiveCustomTargets({ ...empty, classIds }, { ...prediction, classIds })).toThrow('class');
    }
  });

  it('rejects invalid labels, boxes and overflow before rectangular matching', () => {
    const prediction = { classIds: two, outputs: outputs(2, 1) };
    const check = (labels: Int32Array, boxes: Float32Array) =>
      () => receiveCustomTargets({ ...single, targets: { labels, boxes } }, prediction);
    expect(check(Int32Array.of(2), single.targets.boxes)).toThrow('class range');
    expect(check(Int32Array.of(0), new Float32Array(3))).toThrow('shapes');
    expect(check(Int32Array.of(0), Float32Array.of(NaN, 0.5, 0.2, 0.2))).toThrow('Target boxes');
    expect(check(new Int32Array(301), Float32Array.from(Array(301).fill(left).flat()))).toThrow('Too many targets');
    const wrong = { ...empty.targets, boxes: single.targets.boxes };
    expect(() => receiveCustomTargets({ ...empty, targets: wrong }, prediction)).toThrow('shapes');
  });

  it('checks output names, type and axes before flattening, including accidental COCO logits', () => {
    const raw = outputs(2);
    const check = (change: Record<string, Tensor>) =>
      () => receiveCustomTargets(empty, { classIds: two, outputs: { ...raw, ...change } });
    expect(() => receiveCustomTargets({ ...empty, classIds: one }, { classIds: one, outputs: raw })).toThrow('logits');
    const renamed = { scores: raw.logits, boxes: raw.boxes };
    expect(() => receiveCustomTargets(empty, { classIds: two, outputs: renamed })).toThrow('logits');
    expect(check({ logits: new Tensor('float32', new Float32Array(24_000), [1, 300, 80]) })).toThrow('logits');
    expect(check({ logits: new Tensor('float32', raw.logits.data, [1, 2, 300]) })).toThrow('logits');
    expect(check({ logits: new Tensor('float32', raw.logits.data, [300, 2]) })).toThrow('logits');
    expect(check({ boxes: new Tensor('float32', raw.boxes.data, [1, 4, 300]) })).toThrow('boxes');
    expect(check({ boxes: new Tensor('float32', raw.boxes.data, [2, 150, 4]) })).toThrow('boxes');
    expect(check({ logits: new Tensor('int32', new Int32Array(600), [1, 300, 2]) })).toThrow('logits');
    expect(check({ classInput: raw.logits })).toThrow('Unexpected outputs');
  });

  it('does not trust the declared dtype, dimensions or inherited keys of a raw output', () => {
    const { boxes, logits } = outputs(2);
    const check = (data: Float32Array | Int32Array) => () => receiveCustomTargets(empty, {
      classIds: two, outputs: { boxes, logits: { type: 'float32', dims: [1, 300, 2], data } },
    });
    expect(check(new Int32Array(600))).toThrow('logits');
    expect(check(new Float32Array(599))).toThrow('shapes');
    const inherited = Object.assign(Object.create({ logits }), { boxes, extra: logits });
    expect(() => receiveCustomTargets(empty, { classIds: two, outputs: inherited })).toThrow('logits');
  });

  it('checks all prediction values even when there are no positive matches', () => {
    for (const name of ['logits', 'boxes'] as const) {
      for (const value of [NaN, Infinity, -Infinity]) {
        const raw = outputs(2);
        const data = raw[name].data;
        data[data.length - 1] = value;
        expect(() => receiveCustomTargets(empty, { classIds: two, outputs: raw })).toThrow('non-finite');
      }
    }
  });
});
