import { Tensor } from 'onnxruntime-web/wasm';
import { describe, expect, it } from 'vitest';
import { buildDFineLossTargets } from '../src/ml/detection/loss';
import type { DetectionTargets } from '../src/ml/detection/matching';

const queries = 300;
const one = ['z'] as const;
const two = ['z', 'a'] as const; // Stable IDs in project order, independent of display names.
const left = [0.125, 0.25, 0.25, 0.5];
const right = [0.875, 0.75, 0.25, 0.5];
const empty: DetectionTargets = { labels: new Int32Array(), boxes: new Float32Array() };

// A generated 4×2 grayscale image. Each lit pixel represents one object.
// Synthesize raw outputs only. No session, detector weights or training.
function outputs(k: 1 | 2, first = 0, last = 0) {
  const pixels = Uint8Array.of(first, 0, 0, 0, 0, 0, 0, last);
  const logits = new Float32Array(queries * k).fill(-8);
  const boxes = new Float32Array(queries * 4);
  for (let q = 0; q < queries; q++) boxes.set([0.5, 0.5, 0.1, 0.1], q * 4);
  pixels.forEach((value, i) => {
    if (!value) return;
    const q = i === 0 ? 0 : queries - 1;
    logits[q * k + value - 1] = 8;
    boxes.set([(i % 4 + 0.5) / 4, (Math.floor(i / 4) + 0.5) / 2, 1 / 4, 1 / 2], q * 4);
  });
  return {
    logits: new Tensor('float32', logits, [1, queries, k]),
    boxes: new Tensor('float32', boxes, [1, queries, 4]),
  };
}

// Executable specification for the future receiver. The arrays alone do not
// identify the encoder's class order or distinguish unreviewed from empty.
function receive(
  modelIds: readonly string[], encodedIds: readonly string[], review: 'unreviewed' | 'complete' | 'empty',
  targets: DetectionTargets, raw: Record<string, Tensor>,
) {
  const classes = modelIds.length;
  if ((classes !== 1 && classes !== 2) || new Set(modelIds).size !== classes
    || encodedIds.length !== classes || modelIds.some((id, i) => !id.trim() || id !== encodedIds[i])) {
    throw new Error('Unexpected class ID or order');
  }
  if ((review !== 'complete' && review !== 'empty') || (review === 'empty') !== (targets.labels.length === 0)) {
    throw new Error('Inconsistent review');
  }
  if (targets.labels.length > queries) throw new Error('Too many targets');
  function read(name: string, width: number) {
    const t = raw[name];
    if (t?.type !== 'float32' || !(t.data instanceof Float32Array)
      || t.dims.length !== 3 || t.dims[0] !== 1 || t.dims[1] !== queries || t.dims[2] !== width) {
      throw new Error('Invalid output ' + name);
    }
    return t.data;
  }
  if (Object.keys(raw).length !== 2) throw new Error('Unexpected outputs');
  return buildDFineLossTargets({ logits: read('logits', classes), boxes: read('boxes', 4) }, targets, { queries, classes });
}

describe('custom detector handoff without a model', () => {
  it('keeps one or two instances of the same class and the last query for K=1', () => {
    const single = { labels: Int32Array.of(0), boxes: Float32Array.from(left) };
    const pair = { labels: Int32Array.of(0, 0), boxes: Float32Array.of(...left, ...right) };
    expect(receive(one, one, 'complete', single, outputs(1, 1)).matches.predictionIndices).toEqual(Int32Array.of(0));
    const loss = receive(one, one, 'complete', pair, outputs(1, 1, 1));
    expect(loss.matches.predictionIndices).toEqual(Int32Array.of(0, 299));
    expect(loss.targetScores).toHaveLength(300);
    expect(loss.normalizer).toBe(2);
    expect(receive(one, one, 'empty', empty, outputs(1)).matches.targetIndices).toHaveLength(0);
  });

  it('addresses K=2 scores by class ID order even when annotations are reversed', () => {
    const pair = { labels: Int32Array.of(1, 0), boxes: Float32Array.of(...right, ...left) };
    const loss = receive(two, two, 'complete', pair, outputs(2, 1, 2));
    expect(loss.matches.targetIndices).toEqual(Int32Array.of(1, 0));
    expect(loss.targetScores).toHaveLength(600);
    expect(loss.targetScores.slice(0, 2)).toEqual(Float32Array.of(1, 0));
    expect(loss.targetScores.slice(-2)).toEqual(Float32Array.of(0, 1));
  });

  it('keeps only explicitly reviewed negatives and rejects inconsistent states', () => {
    const raw = outputs(2);
    const negative = receive(two, two, 'empty', empty, raw);
    expect(negative.matchedBoxes).toHaveLength(0);
    expect(negative.vflWeights).toHaveLength(600);
    expect(negative.vflWeights.every(value => value > 0)).toBe(true);
    for (const review of ['unreviewed', 'complete'] as const) {
      expect(() => receive(two, two, review, empty, raw)).toThrow('review');
    }
    const single = { labels: Int32Array.of(0), boxes: Float32Array.from(left) };
    expect(() => receive(two, two, 'empty', single, raw)).toThrow('review');
    expect(() => receive(two, two, 'unreviewed', single, raw)).toThrow('review');
  });

  it('rejects an unknown or reordered ID, an invalid label and overflow before rectangular matching', () => {
    const raw = outputs(2, 1);
    const single = { labels: Int32Array.of(0), boxes: Float32Array.from(left) };
    for (const ids of [['z', '?'], ['a', 'z'], one]) {
      expect(() => receive(two, ids, 'complete', single, raw)).toThrow('class ID');
    }
    const duplicate = ['z', 'z'];
    expect(() => receive(duplicate, duplicate, 'empty', empty, raw)).toThrow('class ID');
    const unknown = { labels: Int32Array.of(2), boxes: Float32Array.from(left) };
    expect(() => receive(two, two, 'complete', unknown, raw)).toThrow('class range');
    const excess = { labels: new Int32Array(301), boxes: Float32Array.from(Array(301).fill(left).flat()) };
    expect(() => receive(two, two, 'complete', excess, raw)).toThrow('Too many targets');
  });

  it('checks output names, type and axes before flattening, including accidental COCO logits', () => {
    const raw = outputs(2);
    const check = (change: Record<string, Tensor>) => () => receive(two, two, 'empty', empty, { ...raw, ...change });
    expect(() => receive(one, one, 'empty', empty, raw)).toThrow('logits');
    expect(() => receive(two, two, 'empty', empty, { scores: raw.logits, boxes: raw.boxes })).toThrow('logits');
    expect(check({ logits: new Tensor('float32', new Float32Array(24_000), [1, 300, 80]) })).toThrow('logits');
    expect(check({ logits: new Tensor('float32', raw.logits.data, [1, 2, 300]) })).toThrow('logits');
    expect(check({ boxes: new Tensor('float32', raw.boxes.data, [1, 4, 300]) })).toThrow('boxes');
    expect(check({ logits: new Tensor('int32', new Int32Array(600), [1, 300, 2]) })).toThrow('logits');
    expect(check({ classInput: raw.logits })).toThrow('Unexpected outputs');
  });
});
